package fetch

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	contextdev "github.com/context-dot-dev/context-go-sdk/v2"
	"github.com/context-dot-dev/context-go-sdk/v2/option"
)

const (
	maxConcurrentScrapes     = 20
	scrapeRetries            = 0
	freshPageAgeMs           = 0
	zdrHeader                = "X-Context-ZDR"
	zdrConfirmed             = "true"
	zdrCacheStatus           = "zdr"
	emptyContentError        = EmptyContentError
	maxDownloadResponseBytes = 32 * 1024 * 1024
	downloadTimeout          = 60 * time.Second
)

type scrapeResponseLimitKey struct{}

func withScrapeResponseLimit(ctx context.Context, limit int64) context.Context {
	return context.WithValue(ctx, scrapeResponseLimitKey{}, limit)
}

type ContextDevFetcher struct {
	web   contextdev.WebService
	slots chan struct{}
}

func NewContextDevFetcher(apiKey string) *ContextDevFetcher {
	return newContextDevFetcher(apiKey, option.WithEnvironmentProduction())
}

func newContextDevFetcher(apiKey string, endpoint option.RequestOption) *ContextDevFetcher {
	client := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	return &ContextDevFetcher{
		web: contextdev.NewWebService(
			endpoint,
			option.WithAPIKey(apiKey),
			option.WithHTTPClient(client),
			option.WithMaxRetries(scrapeRetries),
			option.WithMiddleware(limitScrapeResponse),
		),
		slots: make(chan struct{}, maxConcurrentScrapes),
	}
}

func limitScrapeResponse(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	limit := int64(maxResponseBytes)
	if custom, ok := req.Context().Value(scrapeResponseLimitKey{}).(int64); ok && custom > 0 {
		limit = custom
	}
	resp, err := next(req)
	if err == nil {
		resp.Body = http.MaxBytesReader(nil, resp.Body, limit)
	}
	return resp, err
}

func (f *ContextDevFetcher) FetchURLs(ctx context.Context, urls []string) []FetchedPage {
	return CompletedPages(f.FetchURLResults(ctx, urls))
}

// Context.dev's batch endpoint does not support ZDR. Share one live scrape
// per distinct URL within this call, never across callers.
func (f *ContextDevFetcher) FetchURLResults(ctx context.Context, urls []string) []URLResult {
	return f.FetchURLResultsWithOptions(ctx, urls, Options{})
}

func (f *ContextDevFetcher) FetchURLResultsWithOptions(ctx context.Context, urls []string, opts Options) []URLResult {
	ctx, cancel := context.WithTimeout(ctx, fetchTimeout)
	defer cancel()

	results := make([]URLResult, len(urls))
	positions := make(map[string][]int, len(urls))
	for i, raw := range urls {
		target, err := url.Parse(strings.TrimSpace(raw))
		if err != nil || target.Hostname() == "" || target.User != nil || (target.Scheme != "https" && target.Scheme != "http") {
			results[i] = URLResult{URL: raw, Status: FetchStatusFailed, Error: fetchProviderError}
			continue
		}
		target.Fragment = ""
		key := target.String()
		positions[key] = append(positions[key], i)
	}

	var wg sync.WaitGroup
	for target, indexes := range positions {
		wg.Go(func() {
			result := f.scrape(ctx, target, opts.MaxContentChars)
			for _, i := range indexes {
				results[i] = result
				results[i].URL = urls[i]
			}
		})
	}
	wg.Wait()
	return results
}

func (f *ContextDevFetcher) scrape(ctx context.Context, target string, maxChars int) URLResult {
	failed := URLResult{Status: FetchStatusFailed, Error: fetchProviderError}
	select {
	case f.slots <- struct{}{}:
		defer func() { <-f.slots }()
	case <-ctx.Done():
		return failed
	}

	var resp *http.Response
	page, err := f.web.Scrape(ctx, contextdev.WebScrapeParams{
		URL:      target,
		Formats:  contextdev.WebScrapeParamsFormats{Markdown: contextdev.Bool(true)},
		Zdr:      contextdev.WebScrapeParamsZdrEnabled,
		MaxAgeMs: contextdev.Int(freshPageAgeMs),
	}, option.WithResponseInto(&resp))
	if err != nil || page == nil || resp == nil || resp.StatusCode != http.StatusOK || resp.Header.Get(zdrHeader) != zdrConfirmed {
		return failed
	}
	cache := page.CacheMetadata
	if cache.Status != zdrCacheStatus || !cache.JSON.AgeMs.Valid() || cache.AgeMs != freshPageAgeMs {
		return failed
	}
	if !page.Markdown.Requested || !page.Markdown.Success {
		return failed
	}
	text := strings.TrimSpace(page.Markdown.Data)
	if text == "" {
		return URLResult{Status: FetchStatusFailed, Error: emptyContentError}
	}
	content, truncated := TruncateTo(text, maxChars)
	return URLResult{Status: FetchStatusCompleted, Content: content, Truncated: truncated}
}

func (f *ContextDevFetcher) DownloadURL(ctx context.Context, rawURL string, opts DownloadOptions) DownloadResult {
	ctx, cancel := context.WithTimeout(ctx, downloadTimeout)
	defer cancel()

	target, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || target.Hostname() == "" || target.User != nil || (target.Scheme != "https" && target.Scheme != "http") {
		return DownloadResult{URL: rawURL, Status: FetchStatusFailed, Error: fetchProviderError}
	}
	target.Fragment = ""

	effectiveMaxBytes := opts.MaxBytes
	if effectiveMaxBytes <= 0 {
		effectiveMaxBytes = DefaultMaxDownloadBytes
	}
	if effectiveMaxBytes > MaxDownloadBytes {
		effectiveMaxBytes = MaxDownloadBytes
	}

	result := f.download(ctx, target.String(), effectiveMaxBytes)
	result.URL = rawURL
	return result
}

func (f *ContextDevFetcher) download(ctx context.Context, target string, maxBytes int) DownloadResult {
	failed := DownloadResult{Status: FetchStatusFailed, Error: fetchProviderError}
	select {
	case f.slots <- struct{}{}:
		defer func() { <-f.slots }()
	case <-ctx.Done():
		return failed
	}

	var resp *http.Response
	scrapeCtx := withScrapeResponseLimit(ctx, maxDownloadResponseBytes)
	page, err := f.web.Scrape(scrapeCtx, contextdev.WebScrapeParams{
		URL:      target,
		Formats:  contextdev.WebScrapeParamsFormats{Bytes: contextdev.Bool(true), Markdown: contextdev.Bool(true)},
		Zdr:      contextdev.WebScrapeParamsZdrEnabled,
		MaxAgeMs: contextdev.Int(freshPageAgeMs),
	}, option.WithResponseInto(&resp))
	if err != nil || page == nil || resp == nil || resp.StatusCode != http.StatusOK || resp.Header.Get(zdrHeader) != zdrConfirmed {
		return failed
	}
	cache := page.CacheMetadata
	if cache.Status != zdrCacheStatus || !cache.JSON.AgeMs.Valid() || cache.AgeMs != freshPageAgeMs {
		return failed
	}
	if !page.Bytes.Requested || !page.Bytes.Success {
		return failed
	}
	encoded := strings.TrimSpace(page.Bytes.Data.Base64)
	if encoded == "" {
		return DownloadResult{Status: FetchStatusFailed, Error: emptyContentError}
	}
	raw, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return failed
	}
	if len(raw) == 0 {
		return DownloadResult{Status: FetchStatusFailed, Error: emptyContentError}
	}
	if len(raw) > maxBytes {
		return DownloadResult{Status: FetchStatusFailed, Error: DownloadTooLargeError}
	}

	var markdown string
	var truncated bool
	if page.Markdown.Requested && page.Markdown.Success {
		if text := strings.TrimSpace(page.Markdown.Data); text != "" {
			markdown, truncated = TruncateTo(text, DefaultMaxContentLength)
		}
	}

	sum := sha256.Sum256(raw)
	return DownloadResult{
		FinalURL:    strings.TrimSpace(page.URL),
		Status:      FetchStatusCompleted,
		ContentType: strings.TrimSpace(page.Bytes.Data.ContentType),
		SizeBytes:   len(raw),
		SHA256:      hex.EncodeToString(sum[:]),
		Base64:      base64.StdEncoding.EncodeToString(raw),
		Markdown:    markdown,
		Truncated:   truncated,
	}
}
