package fetch

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	log "github.com/sirupsen/logrus"
)

const (
	// DefaultMaxContentLength is the default per-page character cap.
	DefaultMaxContentLength = 50000
	// NoContentLengthLimit disables per-page character truncation.
	NoContentLengthLimit = -1
	// DefaultMaxDownloadBytes is the default raw file size cap for downloads.
	DefaultMaxDownloadBytes = 16 * 1024 * 1024
	// MaxDownloadBytes is the hard raw file size cap for downloads.
	MaxDownloadBytes = 16 * 1024 * 1024
	// EmptyContentError is reported when an upstream response contains no body.
	EmptyContentError = "empty content returned"
	// DownloadTooLargeError is reported when a downloaded file exceeds the byte limit.
	DownloadTooLargeError = "file exceeds maximum download size"
	// maxContentLength caps the per-page text returned to callers.
	maxContentLength = DefaultMaxContentLength
	truncationNotice = "\n\n[content truncated]"
	// maxResponseBytes caps how much of the Exa API response we read.
	maxResponseBytes = 8 * 1024 * 1024
	// fetchTimeout is the HTTP deadline for the Exa contents call.
	fetchTimeout = 30 * time.Second
	// exaContentsURL is the Exa Contents endpoint.
	exaContentsURL = "https://api.exa.ai/contents"
	// exaMaxAgeHours caps cached content age; older results trigger a fresh
	// crawl. Exa now treats `maxAgeHours` as the single freshness control
	// (the legacy `livecrawl` flag was deprecated and rejects requests that
	// set both).
	exaMaxAgeHours     = 2
	fetchProviderError = "upstream content fetch failed"
)

// Options configures a URL fetch call.
type Options struct {
	MaxContentChars int
}

// FetchedPage represents a fetched URL and its text content
type FetchedPage struct {
	URL            string `json:"url"`
	Content        string `json:"content"`
	Truncated      bool   `json:"truncated,omitempty"`
	InjectionCheck string `json:"injection_check,omitempty"`
}

const (
	FetchStatusCompleted = "completed"
	FetchStatusFailed    = "failed"
)

type URLResult struct {
	URL            string `json:"url"`
	Status         string `json:"status"`
	Content        string `json:"content,omitempty"`
	Truncated      bool   `json:"truncated,omitempty"`
	Error          string `json:"error,omitempty"`
	InjectionCheck string `json:"injection_check,omitempty"`
}

// DownloadOptions configures a URL download call.
type DownloadOptions struct {
	MaxBytes int
}

// DownloadResult represents a downloaded file and its metadata.
type DownloadResult struct {
	URL            string `json:"url"`
	FinalURL       string `json:"final_url,omitempty"`
	Status         string `json:"status"`
	ContentType    string `json:"content_type,omitempty"`
	SizeBytes      int    `json:"size_bytes,omitempty"`
	SHA256         string `json:"sha256,omitempty"`
	Base64         string `json:"base64,omitempty"`
	Markdown       string `json:"markdown,omitempty"`
	Truncated      bool   `json:"truncated,omitempty"`
	Error          string `json:"error,omitempty"`
	InjectionCheck string `json:"injection_check,omitempty" jsonschema:"passed covers the complete text file. extracted_text_only covers the provider's extracted text and metadata; binary contents remain untrusted. blocked means the file was withheld for prompt injection. disabled means screening was off."`
}

// Fetcher fetches URL contents via the Exa /contents endpoint.
type Fetcher struct {
	client *http.Client
	apiURL string
	apiKey string
}

// NewFetcher creates a new URL fetcher backed by Exa Contents.
func NewFetcher(apiKey string) *Fetcher {
	return &Fetcher{
		client: &http.Client{Timeout: fetchTimeout},
		apiURL: exaContentsURL,
		apiKey: apiKey,
	}
}

type exaContentsRequest struct {
	URLs        []string `json:"urls"`
	Text        bool     `json:"text"`
	MaxAgeHours int      `json:"maxAgeHours"`
}

type exaContentsResponse struct {
	Results []exaContentsResult `json:"results"`
}

type exaContentsResult struct {
	URL  string `json:"url"`
	Text string `json:"text"`
}

// FetchURLs fetches the contents of the given URLs in a single batched call.
func (f *Fetcher) FetchURLs(ctx context.Context, urls []string) []FetchedPage {
	return CompletedPages(f.FetchURLResults(ctx, urls))
}

func CompletedPages(results []URLResult) []FetchedPage {
	pages := make([]FetchedPage, 0, len(results))
	for _, result := range results {
		if result.Status != FetchStatusCompleted || result.Content == "" {
			continue
		}
		pages = append(pages, FetchedPage{
			URL:            result.URL,
			Content:        result.Content,
			Truncated:      result.Truncated,
			InjectionCheck: result.InjectionCheck,
		})
	}
	return pages
}

func (f *Fetcher) FetchURLResults(ctx context.Context, urls []string) []URLResult {
	return f.FetchURLResultsWithOptions(ctx, urls, Options{})
}

func (f *Fetcher) FetchURLResultsWithOptions(ctx context.Context, urls []string, opts Options) []URLResult {
	results := make([]URLResult, len(urls))
	for i, u := range urls {
		results[i] = URLResult{URL: u, Status: FetchStatusFailed}
	}
	if len(urls) == 0 {
		return results
	}

	contents, err := f.callExa(ctx, urls)
	if err != nil {
		log.Debug("Exa contents call failed")
		for i := range results {
			results[i].Error = fetchProviderError
		}
		return results
	}

	for i, rawURL := range urls {
		text := strings.TrimSpace(contents[rawURL])
		if text == "" {
			results[i].Error = EmptyContentError
			continue
		}
		results[i].Status = FetchStatusCompleted
		results[i].Content, results[i].Truncated = TruncateTo(text, opts.MaxContentChars)
	}
	return results
}

func (f *Fetcher) callExa(ctx context.Context, urls []string) (map[string]string, error) {
	reqBody := exaContentsRequest{
		URLs:        urls,
		Text:        true,
		MaxAgeHours: exaMaxAgeHours,
	}
	bodyBytes, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, f.apiURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", f.apiKey)

	resp, err := f.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return nil, err
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("exa API status %d", resp.StatusCode)
	}

	var exaResp exaContentsResponse
	if err := json.Unmarshal(body, &exaResp); err != nil {
		return nil, fmt.Errorf("unmarshal response: %w", err)
	}

	contents := make(map[string]string, len(exaResp.Results))
	for _, item := range exaResp.Results {
		contents[item.URL] = item.Text
	}
	return contents, nil
}

// TruncateTo caps s at maxChars Unicode code points (defaulting to
// DefaultMaxContentLength when maxChars == 0, and skipping truncation when
// maxChars == NoContentLengthLimit) and reports whether truncation occurred.
func TruncateTo(s string, maxChars int) (string, bool) {
	if maxChars == NoContentLengthLimit {
		return s, false
	}
	limit := maxChars
	if limit <= 0 {
		limit = DefaultMaxContentLength
	}
	runes := []rune(s)
	if len(runes) > limit {
		return string(runes[:limit]) + truncationNotice, true
	}
	return s, false
}

func truncate(s string) string {
	out, _ := TruncateTo(s, DefaultMaxContentLength)
	return out
}
