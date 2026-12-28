package localtest

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
)

// localTestBlockedTrigger is a sentinel phrase the local-test-mode fake
// safeguard flags as a violation. Tests include it in the query (or a
// fetched URL's content) when they want to exercise the end-to-end
// safety-blocked path without standing up a real safeguard model.
const localTestBlockedTrigger = "pii-test-trigger"

type localTestSafeguard struct{}

// Check returns a violation when the content contains the trigger phrase so
// the integration matrix can assert router-side behavior on blocked tool
// calls (web_search_call.status == "blocked", public reason constant).
func (localTestSafeguard) Check(_ context.Context, content string) (*safeguard.CheckResult, error) {
	if strings.Contains(strings.ToLower(content), localTestBlockedTrigger) {
		return &safeguard.CheckResult{
			Violation:   true,
			Probability: 1,
		}, nil
	}
	return &safeguard.CheckResult{Violation: false}, nil
}

// Enabled reports whether the server should serve deterministic fixtures
// instead of calling real providers.
func Enabled() bool {
	return os.Getenv("LOCAL_TEST_MODE") == "1"
}

// CallRecorder captures the most recent search and fetch calls seen by
// the fixture-mode MCP service. The eval harness reads this record through
// the /debug/last-call endpoint to assert that request-shaping options
// (user_location, allowed_domains, excluded_domains, category, etc.) are
// plumbed end-to-end from the caller through the router into the MCP tools.
//
// The recorder is only wired up when LOCAL_TEST_MODE=1 so it cannot leak
// request metadata from a real deployment.
type CallRecorder struct {
	mu sync.Mutex

	lastSearchAt    time.Time
	lastSearchQuery string
	lastSearchOpts  search.Options

	lastFetchAt       time.Time
	lastFetchURLs     []string
	lastFetchMaxChars int

	lastDownloadAt       time.Time
	lastDownloadURL      string
	lastDownloadMaxBytes int
}

// NewCallRecorder returns an empty recorder ready to be handed to the
// fixture searcher/fetcher.
func NewCallRecorder() *CallRecorder {
	return &CallRecorder{}
}

func (r *CallRecorder) recordSearch(query string, opts search.Options) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastSearchAt = time.Now().UTC()
	r.lastSearchQuery = query
	r.lastSearchOpts = opts
}

func (r *CallRecorder) recordFetch(urls []string, maxChars int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastFetchAt = time.Now().UTC()
	copied := make([]string, len(urls))
	copy(copied, urls)
	r.lastFetchURLs = copied
	r.lastFetchMaxChars = maxChars
}

// LastSearch returns a snapshot of the most recent search call.
func (r *CallRecorder) LastSearch() (time.Time, string, search.Options) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastSearchAt, r.lastSearchQuery, r.lastSearchOpts
}

// LastFetch returns a snapshot of the most recent fetch call: when it was
// made, its URLs, and the max_content_chars it passed.
func (r *CallRecorder) LastFetch() (time.Time, []string, int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	copied := make([]string, len(r.lastFetchURLs))
	copy(copied, r.lastFetchURLs)
	return r.lastFetchAt, copied, r.lastFetchMaxChars
}

func (r *CallRecorder) recordDownload(rawURL string, maxBytes int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastDownloadAt = time.Now().UTC()
	r.lastDownloadURL = rawURL
	r.lastDownloadMaxBytes = maxBytes
}

// LastDownload returns a snapshot of the most recent download call: when it
// was made, its URL, and the max_bytes it passed.
func (r *CallRecorder) LastDownload() (time.Time, string, int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastDownloadAt, r.lastDownloadURL, r.lastDownloadMaxBytes
}

// NewService builds a tools.Service backed by fixture search, fetch, and
// safeguard implementations, along with the recorder they report to. Without
// a PII redactor it checks queries with a fixture one that masks nothing.
func NewService(piiRedactor safeguard.PIIRedactor) (*tools.Service, *CallRecorder) {
	if piiRedactor == nil {
		piiRedactor = localTestPIIRedactor{}
	}
	recorder := NewCallRecorder()
	searcher := localTestSearcher{recorder: recorder}
	fetcher := localTestFetcher{recorder: recorder}
	return tools.NewService(searcher, fetcher, localTestSafeguard{}, piiRedactor), recorder
}

// localTestPIIRedactor stands in for the privacy filter when local test mode
// runs without one, so a search that asks for the PII check gets one.
type localTestPIIRedactor struct{}

func (localTestPIIRedactor) Redact(_ context.Context, content, _ string, _ http.Header) (safeguard.PIIRedactionResult, error) {
	noRequests := 0
	return safeguard.PIIRedactionResult{Text: content, BillableRequests: &noRequests}, nil
}

type localTestSearcher struct {
	recorder *CallRecorder
}

func (localTestSearcher) Name() string {
	return "local-test"
}

func (s localTestSearcher) Search(_ context.Context, query string, opts search.Options) ([]search.Result, error) {
	if s.recorder != nil {
		s.recorder.recordSearch(query, opts)
	}
	results := []search.Result{
		{
			Title:         "Local Cat Almanac 2026",
			URL:           "https://local.test/cats/almanac",
			Content:       "A short almanac entry about Nimbus the cat and the morning routine.",
			PublishedDate: "2026-01-15",
			Author:        "Local Test Authors",
		},
		{
			Title:   "Neighborhood Cat Gazette",
			URL:     "https://local.test/cats/gazette",
			Content: "A local column about cats in the sunroom and the cushions they prefer.",
		},
	}

	if strings.Contains(strings.ToLower(query), "gazette") {
		results[0], results[1] = results[1], results[0]
	}

	if opts.MaxResults > 0 && len(results) > opts.MaxResults {
		results = results[:opts.MaxResults]
	}

	return results, nil
}

type localTestFetcher struct {
	recorder *CallRecorder
}

func (f localTestFetcher) FetchURLs(ctx context.Context, urls []string) []fetch.FetchedPage {
	results := f.FetchURLResults(ctx, urls)
	pages := make([]fetch.FetchedPage, 0, len(results))
	for _, result := range results {
		if result.Status != fetch.FetchStatusCompleted {
			continue
		}
		pages = append(pages, fetch.FetchedPage{
			URL:     result.URL,
			Content: result.Content,
		})
	}
	return pages
}

func (f localTestFetcher) FetchURLResults(ctx context.Context, urls []string) []fetch.URLResult {
	return f.FetchURLResultsWithOptions(ctx, urls, fetch.Options{})
}

func (f localTestFetcher) FetchURLResultsWithOptions(_ context.Context, urls []string, opts fetch.Options) []fetch.URLResult {
	if f.recorder != nil {
		f.recorder.recordFetch(urls, opts.MaxContentChars)
	}
	results := make([]fetch.URLResult, 0, len(urls))
	for _, rawURL := range urls {
		var content string
		switch rawURL {
		case "https://local.test/cats/almanac":
			content = "Local Cat Almanac 2026 says Nimbus naps for exactly 17 minutes after breakfast before inspecting the window."
		case "https://local.test/cats/gazette":
			content = "Neighborhood Cat Gazette reports that the cats in the sunroom prefer saffron cushions because they stay warm in the afternoon light."
		case "https://local.test/blocked-page":
			content = "This fixture contains the " + localTestBlockedTrigger + " phrase so that the injection safeguard marks the fetch blocked."
		default:
			results = append(results, fetch.URLResult{
				URL:    rawURL,
				Status: fetch.FetchStatusFailed,
				Error:  "local test fixture not found",
			})
			continue
		}
		text, truncated := fetch.TruncateTo(content, opts.MaxContentChars)
		results = append(results, fetch.URLResult{
			URL:       rawURL,
			Status:    fetch.FetchStatusCompleted,
			Content:   text,
			Truncated: truncated,
		})
	}
	return results
}

const (
	localFixtureNotFoundError = "local test fixture not found"
	contentTypePDF            = "application/pdf"
	contentTypeCSV            = "text/csv; charset=utf-8"
	contentTypeHTML           = "text/html; charset=utf-8"
)

func (f localTestFetcher) DownloadURL(_ context.Context, rawURL string, opts fetch.DownloadOptions) fetch.DownloadResult {
	if f.recorder != nil {
		f.recorder.recordDownload(rawURL, opts.MaxBytes)
	}

	target, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || target.Hostname() == "" || target.User != nil || (target.Scheme != "https" && target.Scheme != "http") {
		return fetch.DownloadResult{URL: rawURL, Status: fetch.FetchStatusFailed, Error: localFixtureNotFoundError}
	}
	target.Fragment = ""
	normalizedURL := target.String()

	effectiveMaxBytes := opts.MaxBytes
	if effectiveMaxBytes <= 0 {
		effectiveMaxBytes = fetch.DefaultMaxDownloadBytes
	}
	if effectiveMaxBytes > fetch.MaxDownloadBytes {
		effectiveMaxBytes = fetch.MaxDownloadBytes
	}

	var (
		raw         []byte
		contentType string
		markdown    string
	)
	switch normalizedURL {
	case "https://local.test/cats/almanac.pdf":
		raw = []byte("%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n")
		contentType = contentTypePDF
		markdown = "# Local Cat Almanac 2026\n\nNimbus naps for exactly 17 minutes after breakfast before inspecting the window."
	case "https://local.test/cats/metrics.csv":
		raw = []byte("cat,nap_minutes,cushion\nNimbus,17,saffron\n")
		contentType = contentTypeCSV
	case "https://local.test/cats/almanac":
		markdown = "Local Cat Almanac 2026 says Nimbus naps for exactly 17 minutes after breakfast before inspecting the window."
		raw = []byte("<!doctype html><html><body><p>" + markdown + "</p></body></html>")
		contentType = contentTypeHTML
	case "https://local.test/cats/gazette":
		markdown = "Neighborhood Cat Gazette reports that the cats in the sunroom prefer saffron cushions because they stay warm in the afternoon light."
		raw = []byte("<!doctype html><html><body><p>" + markdown + "</p></body></html>")
		contentType = contentTypeHTML
	case "https://local.test/blocked-page":
		markdown = "This fixture contains the " + localTestBlockedTrigger + " phrase so that the injection safeguard marks the fetch blocked."
		raw = []byte(markdown)
		contentType = contentTypeHTML
	default:
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  localFixtureNotFoundError,
		}
	}

	if len(raw) > effectiveMaxBytes {
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  fetch.DownloadTooLargeError,
		}
	}

	var truncated bool
	if markdown != "" {
		markdown, truncated = fetch.TruncateTo(markdown, fetch.DefaultMaxContentLength)
	}
	sum := sha256.Sum256(raw)
	return fetch.DownloadResult{
		URL:         rawURL,
		FinalURL:    normalizedURL,
		Status:      fetch.FetchStatusCompleted,
		ContentType: contentType,
		SizeBytes:   len(raw),
		SHA256:      hex.EncodeToString(sum[:]),
		Base64:      base64.StdEncoding.EncodeToString(raw),
		Markdown:    markdown,
		Truncated:   truncated,
	}
}
