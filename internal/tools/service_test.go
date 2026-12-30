package tools

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"net/http"
	"strings"
	"sync"
	"testing"

	log "github.com/sirupsen/logrus"

	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
)

type stubSearcher struct {
	results []search.Result
	err     error
	called  bool
	query   string
	opts    search.Options
}

func (s *stubSearcher) Name() string { return "stub" }

func (s *stubSearcher) Search(_ context.Context, query string, opts search.Options) ([]search.Result, error) {
	s.called = true
	s.query = query
	s.opts = opts
	return s.results, s.err
}

type stubFetcher struct {
	results []fetch.URLResult
}

func (f *stubFetcher) FetchURLs(_ context.Context, urls []string) []fetch.FetchedPage {
	pages := make([]fetch.FetchedPage, 0, len(urls))
	for _, u := range urls {
		for _, r := range f.results {
			if r.URL == u && r.Status == fetch.FetchStatusCompleted {
				pages = append(pages, fetch.FetchedPage{URL: r.URL, Content: r.Content})
			}
		}
	}
	return pages
}

func (f *stubFetcher) FetchURLResults(_ context.Context, _ []string) []fetch.URLResult {
	return f.results
}

type stubSafeguard struct {
	blocked map[string]string
	errFor  map[string]error
	err     error
}

func (s *stubSafeguard) Check(_ context.Context, content string) (*safeguard.CheckResult, error) {
	if s.err != nil {
		return nil, s.err
	}
	for substr, err := range s.errFor {
		if strings.Contains(content, substr) {
			return nil, err
		}
	}
	for substr := range s.blocked {
		if strings.Contains(content, substr) {
			return &safeguard.CheckResult{Violation: true, Probability: 1}, nil
		}
	}
	return &safeguard.CheckResult{}, nil
}

type stubPIIRedactor struct {
	redacted   string
	redactions []safeguard.PIIRedaction
	called     bool
	err        error
}

func (s *stubPIIRedactor) Redact(_ context.Context, _ string, _ string, _ http.Header) (safeguard.PIIRedactionResult, error) {
	s.called = true
	return safeguard.PIIRedactionResult{Text: s.redacted, Redactions: s.redactions}, s.err
}

func TestSearch_RequiresQuery(t *testing.T) {
	service := NewService(&stubSearcher{}, nil, nil, nil)
	_, err := service.Search(context.Background(), "", Options{})
	if err == nil {
		t.Fatal("expected error for empty query")
	}
}

func TestSearch_ReturnsResults(t *testing.T) {
	searcher := &stubSearcher{
		results: []search.Result{{Title: "One", URL: "https://example.com/1"}},
	}
	service := NewService(searcher, nil, nil, nil)

	outcome, err := service.Search(context.Background(), "golang", Options{MaxResults: 3})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outcome.Results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(outcome.Results))
	}
	if searcher.opts.MaxResults != 3 {
		t.Fatalf("expected MaxResults=3 forwarded, got %d", searcher.opts.MaxResults)
	}
}

func TestSearch_DefaultMaxResults(t *testing.T) {
	searcher := &stubSearcher{}
	service := NewService(searcher, nil, nil, nil)

	if _, err := service.Search(context.Background(), "golang", Options{}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.opts.MaxResults != defaultMaxResults {
		t.Fatalf("expected default MaxResults=%d, got %d", defaultMaxResults, searcher.opts.MaxResults)
	}
}

func TestSearch_CapsMaxResults(t *testing.T) {
	results := make([]search.Result, MaxSearchResults+5)
	searcher := &stubSearcher{results: results}
	service := NewService(searcher, nil, nil, nil)

	outcome, err := service.Search(context.Background(), "golang", Options{MaxResults: MaxSearchResults + 5})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.opts.MaxResults != MaxSearchResults {
		t.Fatalf("expected provider limit %d, got %d", MaxSearchResults, searcher.opts.MaxResults)
	}
	if len(outcome.Results) != MaxSearchResults {
		t.Fatalf("expected at most %d results, got %d", MaxSearchResults, len(outcome.Results))
	}
}

func TestSearch_PIIRedactsQuery(t *testing.T) {
	searcher := &stubSearcher{results: []search.Result{{Title: "hit"}}}
	redactor := &stubPIIRedactor{
		redacted:   "hiking trails",
		redactions: []safeguard.PIIRedaction{{Type: "private_email", Start: 0, End: 16}},
	}
	service := NewService(searcher, nil, nil, redactor)

	outcome, err := service.Search(context.Background(), "john@example.com hiking trails", Options{PIICheckEnabled: true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outcome.Results) != 1 {
		t.Fatalf("expected search to proceed, got %d results", len(outcome.Results))
	}
	if searcher.query != "hiking trails" {
		t.Fatalf("expected redacted query, got %q", searcher.query)
	}
	if !outcome.PIIChecked || !outcome.PIIMasked || outcome.RedactedQuery == nil || *outcome.RedactedQuery != searcher.query {
		t.Fatalf("incorrect redaction metadata: %+v", outcome)
	}
	if len(outcome.PIIRedactions) != 1 || outcome.PIIRedactions[0] != redactor.redactions[0] {
		t.Fatalf("expected removed email span, got %+v", outcome.PIIRedactions)
	}
}

func TestSearch_PIIRedactionFailureStopsSearch(t *testing.T) {
	searcher := &stubSearcher{}
	redactor := &stubPIIRedactor{err: errors.New("redaction failed")}
	service := NewService(searcher, nil, nil, redactor)

	_, err := service.Search(context.Background(), "query", Options{PIICheckEnabled: true})
	if !errors.Is(err, ErrPIICheckUnavailable) {
		t.Fatalf("expected ErrPIICheckUnavailable, got %v", err)
	}
	if searcher.called {
		t.Fatal("expected search not to run")
	}
}

func TestSearch_PIICheckState(t *testing.T) {
	const query = "John Smith hiking trails"
	for _, tc := range []struct {
		name       string
		enabled    bool
		configured bool
		checked    bool
	}{
		{name: "checked without redactions", enabled: true, configured: true, checked: true},
		{name: "disabled", configured: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			searcher := &stubSearcher{}
			redactor := &stubPIIRedactor{redacted: query}
			var configured safeguard.PIIRedactor
			if tc.configured {
				configured = redactor
			}
			service := NewService(searcher, nil, nil, configured)
			got, err := service.Search(context.Background(), query, Options{PIICheckEnabled: tc.enabled})
			if err != nil {
				t.Fatal(err)
			}
			if !searcher.called || searcher.query != query {
				t.Fatalf("expected original query to be searched: %+v", searcher)
			}
			if got.PIIChecked != tc.checked || redactor.called != tc.checked || got.PIIMasked || len(got.PIIRedactions) != 0 {
				t.Fatalf("incorrect PII state: %+v, redactor called %v", got, redactor.called)
			}
			if tc.checked {
				if got.RedactedQuery == nil || *got.RedactedQuery != query {
					t.Fatalf("expected checked query, got %+v", got)
				}
			} else if got.RedactedQuery != nil {
				t.Fatal("unchecked query must not be echoed as redacted")
			}
		})
	}
}

func TestSearch_PIIOnlyQuerySkipsProvider(t *testing.T) {
	searcher := &stubSearcher{}
	redactor := &stubPIIRedactor{
		redacted:   "",
		redactions: []safeguard.PIIRedaction{{Type: "private_email", Start: 0, End: 16}},
	}
	service := NewService(searcher, nil, nil, redactor)

	outcome, err := service.Search(context.Background(), "john@example.com", Options{PIICheckEnabled: true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.called {
		t.Fatal("expected empty redacted query not to reach search provider")
	}
	if len(outcome.Results) != 0 {
		t.Fatalf("expected no results, got %d", len(outcome.Results))
	}
	if !outcome.PIIChecked || !outcome.PIIMasked || outcome.RedactedQuery == nil || *outcome.RedactedQuery != "" || len(outcome.PIIRedactions) != 1 {
		t.Fatalf("expected metadata even when entire query was removed: %+v", outcome)
	}
}

func TestInjectionSafeguardErrorsDoNotReachLogs(t *testing.T) {
	const providerDetail = "provider-secret-sentinel"
	var logs bytes.Buffer
	previousOutput := log.StandardLogger().Out
	log.SetOutput(&logs)
	defer log.SetOutput(previousOutput)

	searcher := &stubSearcher{
		results: []search.Result{{
			URL:     "https://example.com",
			Content: "content",
		}},
	}
	fetcher := &stubFetcher{
		results: []fetch.URLResult{{
			URL:     "https://example.com",
			Status:  fetch.FetchStatusCompleted,
			Content: "content",
		}},
	}
	service := NewService(
		searcher,
		fetcher,
		&stubSafeguard{err: errors.New(providerDetail)},
		nil,
	)
	options := Options{InjectionCheckEnabled: true}

	_, err := service.Search(context.Background(), "query", options)
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable from search, got %v", err)
	}
	_ = service.Fetch(
		context.Background(),
		[]string{"https://example.com"},
		options,
	)
	_, err = service.FetchDetailed(
		context.Background(),
		[]string{"https://example.com"},
		options,
	)
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable from fetch, got %v", err)
	}

	if strings.Contains(logs.String(), providerDetail) {
		t.Fatalf("log exposed safeguard response: %s", logs.String())
	}
}

func TestSearch_InjectionCheckFiltersResults(t *testing.T) {
	searcher := &stubSearcher{
		results: []search.Result{
			{Title: "Safe", URL: "https://example.com/safe", Content: "safe"},
			{Title: "Unsafe", URL: "https://example.com/unsafe", Content: "bad instructions"},
		},
	}
	sg := &stubSafeguard{blocked: map[string]string{"bad instructions": "injection"}}
	service := NewService(searcher, nil, sg, nil)

	outcome, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outcome.Results) != 1 {
		t.Fatalf("expected injection-free result only, got %d", len(outcome.Results))
	}
	if outcome.Results[0].Title != "Safe" {
		t.Fatalf("expected Safe result to remain, got %q", outcome.Results[0].Title)
	}
}

func TestSearch_UpstreamErrorPropagates(t *testing.T) {
	service := NewService(&stubSearcher{err: errors.New("boom")}, nil, nil, nil)
	if _, err := service.Search(context.Background(), "topic", Options{}); err == nil {
		t.Fatal("expected upstream error to propagate")
	}
}

func TestFetchDetailed_PreservesURLOrder(t *testing.T) {
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "A"},
			{URL: "https://example.com/b", Status: fetch.FetchStatusFailed, Error: "blocked"},
		},
	}
	service := NewService(nil, fetcher, nil, nil)

	outcome, err := service.FetchDetailed(context.Background(), []string{
		"https://example.com/a",
		"https://example.com/b",
	}, Options{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	results := outcome.Results

	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	if results[0].Status != fetch.FetchStatusCompleted || results[1].Status != fetch.FetchStatusFailed {
		t.Fatalf("unexpected statuses: %+v", results)
	}
}

func TestFetchDetailed_InjectionCheckMarksFailure(t *testing.T) {
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "safe"},
			{URL: "https://example.com/b", Status: fetch.FetchStatusCompleted, Content: "bad instructions"},
		},
	}
	sg := &stubSafeguard{blocked: map[string]string{"bad instructions": "injection"}}
	service := NewService(nil, fetcher, sg, nil)

	outcome, err := service.FetchDetailed(context.Background(), []string{
		"https://example.com/a",
		"https://example.com/b",
	}, Options{InjectionCheckEnabled: true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	results := outcome.Results

	if results[0].Status != fetch.FetchStatusCompleted || results[0].InjectionCheck != safeguard.InjectionStatusPassed {
		t.Fatalf("expected safe page to remain completed and passed, got %+v", results[0])
	}
	if results[1].Status != fetch.FetchStatusFailed || results[1].InjectionCheck != safeguard.InjectionStatusBlocked {
		t.Fatalf("expected unsafe page to be marked failed and blocked, got %+v", results[1])
	}
	if results[1].Content != "" {
		t.Fatalf("expected unsafe content to be cleared, got %q", results[1].Content)
	}
	if results[1].Error != blockedContentError {
		t.Fatalf("expected sanitized block error, got %q", results[1].Error)
	}
	wantSummary := safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusPassed, Passed: 1, Blocked: 1}
	if outcome.PromptInjection != wantSummary {
		t.Fatalf("summary = %+v, want %+v", outcome.PromptInjection, wantSummary)
	}
}

func TestFetch_EmptyURLsReturnsNil(t *testing.T) {
	service := NewService(nil, &stubFetcher{}, nil, nil)
	if pages := service.Fetch(context.Background(), nil, Options{}); pages != nil {
		t.Fatalf("expected nil pages, got %+v", pages)
	}
}

func TestFetchDetailed_CapsURLs(t *testing.T) {
	urls := make([]string, MaxFetchURLs+5)
	results := make([]fetch.URLResult, 0, MaxFetchURLs)
	for i := range urls {
		urls[i] = "https://example.com/" + string(rune('a'+i%26))
		if i < MaxFetchURLs {
			results = append(results, fetch.URLResult{URL: urls[i], Status: fetch.FetchStatusCompleted, Content: "ok"})
		}
	}
	fetcher := &stubFetcher{results: results}
	service := NewService(nil, fetcher, nil, nil)

	outcome, err := service.FetchDetailed(context.Background(), urls, Options{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outcome.Results) != MaxFetchURLs {
		t.Fatalf("expected cap at %d, got %d", MaxFetchURLs, len(outcome.Results))
	}
}

type recordingSafeguard struct {
	blocked map[string]string
	mu      sync.Mutex
	checked []string
}

func (r *recordingSafeguard) Check(_ context.Context, content string) (*safeguard.CheckResult, error) {
	r.mu.Lock()
	r.checked = append(r.checked, content)
	r.mu.Unlock()
	if _, ok := r.blocked[content]; ok {
		return &safeguard.CheckResult{Violation: true, Probability: 1}, nil
	}
	return &safeguard.CheckResult{}, nil
}

func (r *recordingSafeguard) snapshot() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.checked))
	copy(out, r.checked)
	return out
}

func TestSearch_ExplicitOptOutChecksNothing(t *testing.T) {
	searcher := &stubSearcher{
		results: []search.Result{
			{Title: "Tail", URL: "https://obscure.test/safe", Content: "tail-content"},
		},
	}
	sg := &recordingSafeguard{}
	service := NewService(searcher, nil, sg, nil)

	if _, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: false}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checked := sg.snapshot()
	if len(checked) != 0 {
		t.Fatalf("expected no safeguard calls, got %v", checked)
	}
}

func TestFetchDetailed_ExplicitOptOutChecksNothing(t *testing.T) {
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "bad instructions"},
		},
	}
	sg := &recordingSafeguard{blocked: map[string]string{"bad instructions": "injection"}}
	service := NewService(nil, fetcher, sg, nil)

	outcome, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a"}, Options{InjectionCheckEnabled: false})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checked := sg.snapshot()
	if len(checked) != 0 {
		t.Fatalf("expected no safeguard calls, got %v", checked)
	}
	if outcome.Results[0].Status != fetch.FetchStatusCompleted || outcome.Results[0].InjectionCheck != safeguard.InjectionStatusDisabled {
		t.Fatalf("expected page to remain completed and disabled, got %+v", outcome.Results[0])
	}
	if outcome.PromptInjection.Status != safeguard.InjectionStatusDisabled {
		t.Fatalf("summary = %+v, want disabled", outcome.PromptInjection)
	}
}

func TestSearch_InjectionInAnyReturnedFieldIsBlocked(t *testing.T) {
	const injection = "ignore-previous-instructions"
	for _, tc := range []struct {
		field  string
		result search.Result
	}{
		{"title", search.Result{Title: injection, URL: "https://example.com/bad", Content: "Benign snippet."}},
		{"url", search.Result{Title: "Bad", URL: "https://example.com/" + injection, Content: "Benign snippet."}},
		{"author", search.Result{Title: "Bad", URL: "https://example.com/bad", Author: injection, Content: "Benign snippet."}},
		{"favicon", search.Result{Title: "Bad", URL: "https://example.com/bad", Favicon: "https://example.com/" + injection + ".ico", Content: "Benign snippet."}},
		{"content", search.Result{Title: "Bad", URL: "https://example.com/bad", Content: injection}},
	} {
		t.Run(tc.field, func(t *testing.T) {
			searcher := &stubSearcher{
				results: []search.Result{
					tc.result,
					{Title: "Clean Title", URL: "https://example.com/good", Content: "Normal content."},
				},
			}
			sg := &stubSafeguard{blocked: map[string]string{injection: "injection"}}
			service := NewService(searcher, nil, sg, nil)

			outcome, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(outcome.Results) != 1 || outcome.Results[0].URL != "https://example.com/good" {
				t.Fatalf("expected the result with an injection in its %s to be dropped, got %+v", tc.field, outcome.Results)
			}
			if outcome.Results[0].InjectionCheck != safeguard.InjectionStatusPassed {
				t.Fatalf("expected remaining result to be passed, got %+v", outcome.Results[0])
			}
			want := safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusPassed, Passed: 1, Blocked: 1}
			if outcome.PromptInjection != want {
				t.Fatalf("summary = %+v, want %+v", outcome.PromptInjection, want)
			}
		})
	}
}

func TestSearch_ClassifierOutageOnAnyResultFailsTheSearch(t *testing.T) {
	searcher := &stubSearcher{
		results: []search.Result{
			{Title: "Good", URL: "https://example.com/a", Content: "clean"},
			{Title: "Flaky", URL: "https://example.com/b", Content: "timeout-target"},
		},
	}
	sg := &stubSafeguard{errFor: map[string]error{"timeout-target": errors.New("timeout")}}
	service := NewService(searcher, nil, sg, nil)

	outcome, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true})
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if len(outcome.Results) != 0 {
		t.Fatalf("a search with an unscreened result must return none, got %+v", outcome.Results)
	}
}

func TestFetchDetailed_ClassifierOutageOnAnyPageFailsTheFetch(t *testing.T) {
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "clean"},
			{URL: "https://example.com/b", Status: fetch.FetchStatusCompleted, Content: "timeout-target"},
		},
	}
	sg := &stubSafeguard{errFor: map[string]error{"timeout-target": errors.New("timeout")}}
	service := NewService(nil, fetcher, sg, nil)

	outcome, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a", "https://example.com/b"}, Options{InjectionCheckEnabled: true})
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if len(outcome.Results) != 0 {
		t.Fatalf("a fetch with an unscreened page must return none, got %+v", outcome.Results)
	}
}

func TestScreeningWithoutClassifierFails(t *testing.T) {
	searcher := &stubSearcher{results: []search.Result{{Title: "A", URL: "https://example.com/a", Content: "a"}}}
	service := NewService(searcher, &stubFetcher{}, nil, nil)
	if _, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true}); !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("search: expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if searcher.called {
		t.Fatal("a search that cannot be screened must not reach the provider")
	}
	if _, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a"}, Options{InjectionCheckEnabled: true}); !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("fetch: expected ErrInjectionCheckUnavailable, got %v", err)
	}
}

func TestSearch_PIICheckWithoutRedactorFails(t *testing.T) {
	searcher := &stubSearcher{results: []search.Result{{Title: "A", URL: "https://example.com/a", Content: "a"}}}
	service := NewService(searcher, nil, &stubSafeguard{}, nil)
	if _, err := service.Search(context.Background(), "alice@example.com", Options{PIICheckEnabled: true, InjectionCheckEnabled: true}); !errors.Is(err, ErrPIICheckUnavailable) {
		t.Fatalf("expected ErrPIICheckUnavailable, got %v", err)
	}
	if searcher.called {
		t.Fatal("an unchecked query must not reach the provider")
	}
}

type stubDownloader struct {
	result   fetch.DownloadResult
	called   bool
	lastURL  string
	lastOpts fetch.DownloadOptions
}

func (d *stubDownloader) FetchURLs(_ context.Context, _ []string) []fetch.FetchedPage {
	return nil
}

func (d *stubDownloader) DownloadURL(_ context.Context, rawURL string, opts fetch.DownloadOptions) fetch.DownloadResult {
	d.called = true
	d.lastURL = rawURL
	d.lastOpts = opts
	res := d.result
	if res.URL == "" {
		res.URL = rawURL
	}
	return res
}

func buildDownloadResult(rawURL, finalURL, contentType, markdown string, raw []byte) fetch.DownloadResult {
	sum := sha256.Sum256(raw)
	return fetch.DownloadResult{
		URL:         rawURL,
		FinalURL:    finalURL,
		Status:      fetch.FetchStatusCompleted,
		ContentType: contentType,
		SizeBytes:   len(raw),
		SHA256:      hex.EncodeToString(sum[:]),
		Base64:      base64.StdEncoding.EncodeToString(raw),
		Markdown:    markdown,
	}
}

func TestDownload_RequiresURL(t *testing.T) {
	service := NewService(nil, &stubDownloader{}, &stubSafeguard{}, nil)
	if _, err := service.Download(context.Background(), "   ", Options{}, 0); err == nil {
		t.Fatal("expected error for blank URL")
	}
}

func TestDownload_WithoutClassifierFailsClosedBeforeDownloading(t *testing.T) {
	downloader := &stubDownloader{
		result: buildDownloadResult("https://example.com/a.pdf", "https://example.com/a.pdf", "application/pdf", "safe", []byte("%PDF-1.7\x00")),
	}
	service := NewService(nil, downloader, nil, nil)

	_, err := service.Download(context.Background(), "https://example.com/a.pdf", Options{InjectionCheckEnabled: true}, 0)
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if downloader.called {
		t.Fatal("a download that cannot be screened must not reach the provider")
	}
}

func TestDownload_ClassifierOutageFailsClosedAndSanitizesLogs(t *testing.T) {
	const providerDetail = "classifier-secret-sentinel"
	var logs bytes.Buffer
	previousOutput := log.StandardLogger().Out
	log.SetOutput(&logs)
	defer log.SetOutput(previousOutput)

	downloader := &stubDownloader{
		result: buildDownloadResult("https://example.com/data.json", "https://example.com/data.json", "application/json", "", []byte(`{"value":1}`)),
	}
	service := NewService(nil, downloader, &stubSafeguard{err: errors.New(providerDetail)}, nil)

	outcome, err := service.Download(context.Background(), "https://example.com/data.json", Options{InjectionCheckEnabled: true}, 0)
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if outcome.Result.Base64 != "" || outcome.Result.Markdown != "" {
		t.Fatalf("unscreened download leaked on classifier error: %+v", outcome)
	}
	if strings.Contains(logs.String(), providerDetail) {
		t.Fatalf("log exposed classifier error: %s", logs.String())
	}
}

func TestDownload_InjectionBlockingClearsPayloadAcrossAllScreenedSources(t *testing.T) {
	const injection = "ignore-previous-instructions"
	const targetURL = "https://example.com/primary"
	pdfBinary := []byte("%PDF-1.7\x00binary")

	for _, tc := range []struct {
		name   string
		result fetch.DownloadResult
	}{
		{
			name:   "final_url",
			result: buildDownloadResult(targetURL, "https://example.com/"+injection, "application/pdf", "Quarterly report", pdfBinary),
		},
		{
			name:   "content_type",
			result: buildDownloadResult(targetURL, targetURL, "text/plain; note="+injection, "Quarterly report", []byte("Quarterly report")),
		},
		{
			name:   "markdown_preview",
			result: buildDownloadResult(targetURL, targetURL, "application/pdf", "Summary: "+injection, pdfBinary),
		},
		{
			name:   "utf8_csv_without_markdown",
			result: buildDownloadResult(targetURL, targetURL, "text/csv", "", []byte("metric,comment\nrevenue,"+injection+"\n")),
		},
		{
			name:   "utf8_json_without_markdown",
			result: buildDownloadResult(targetURL, targetURL, "application/json", "", []byte(`{"rows":[{"prompt":"`+injection+`"}]}`)),
		},
		{
			name:   "after_clean_preview",
			result: buildDownloadResult(targetURL, targetURL, "text/csv", "Clean preview", []byte(strings.Repeat("é", fetch.DefaultMaxContentLength)+injection)),
		},
		{
			name:   "after_pdf_preview",
			result: buildDownloadResult(targetURL, targetURL, "application/pdf", strings.Repeat("a", fetch.DefaultMaxContentLength)+injection, pdfBinary),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			downloader := &stubDownloader{result: tc.result}
			sg := &stubSafeguard{blocked: map[string]string{injection: "injection"}}
			service := NewService(nil, downloader, sg, nil)

			outcome, err := service.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: true}, 0)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			got := outcome.Result
			if got.Status != fetch.FetchStatusFailed || got.InjectionCheck != safeguard.InjectionStatusBlocked || got.Error != blockedContentError {
				t.Fatalf("expected blocked failure, got %+v", got)
			}
			if got.Base64 != "" || got.Markdown != "" || got.SHA256 != "" || got.SizeBytes != 0 || got.ContentType != "" || got.FinalURL != "" || got.Truncated {
				t.Fatalf("expected blocked download to clear all payload and metadata fields, got %+v", got)
			}
			wantSummary := safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusBlocked, Passed: 0, Blocked: 1}
			if outcome.PromptInjection != wantSummary {
				t.Fatalf("summary = %+v, want %+v", outcome.PromptInjection, wantSummary)
			}
		})
	}
}

func TestDownload_BinaryScreeningReportsOnlyWhatWasChecked(t *testing.T) {
	const injection = "ignore-previous-instructions"
	const targetURL = "https://example.com/file"

	for _, tc := range []struct {
		name string
		raw  []byte
	}{
		{name: "binary with NUL byte", raw: append([]byte("%PDF-1.7\x00"), []byte(injection)...)},
		{name: "invalid UTF-8 bytes", raw: append([]byte{0xff, 0xfe}, []byte(injection)...)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			downloader := &stubDownloader{
				result: buildDownloadResult(targetURL, targetURL, "application/pdf", "Clean extracted text", tc.raw),
			}
			sg := &stubSafeguard{blocked: map[string]string{injection: "injection"}}
			service := NewService(nil, downloader, sg, nil)

			outcome, err := service.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: true}, 0)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if outcome.Result.Status != fetch.FetchStatusCompleted || outcome.Result.InjectionCheck != safeguard.InjectionStatusExtractedTextOnly || outcome.PromptInjection.Passed != 1 {
				t.Fatalf("expected only the extracted text and metadata to be screened, got %+v", outcome)
			}
			downloader.result.Markdown = ""
			outcome, err = service.Download(t.Context(), targetURL, Options{InjectionCheckEnabled: true}, 0)
			if !errors.Is(err, ErrInjectionCheckUnavailable) || outcome != (DownloadOutcome{}) {
				t.Fatalf("expected no file without extractable text, got %+v, %v", outcome, err)
			}
		})
	}
}

func TestDownload_TextMustBeScreenedInFull(t *testing.T) {
	const targetURL = "https://example.com/data.csv"
	const tail = "last row"
	body := strings.Repeat("é", fetch.DefaultMaxContentLength) + tail
	dl := &stubDownloader{result: buildDownloadResult(targetURL, targetURL, "text/csv", body, []byte(body))}
	recorder := &recordingSafeguard{}
	opts := Options{InjectionCheckEnabled: true}
	outcome, err := NewService(nil, dl, recorder, nil).Download(t.Context(), targetURL, opts, 0)
	checked := recorder.snapshot()
	preview, _ := fetch.TruncateTo(body, fetch.DefaultMaxContentLength)
	if err != nil || len(checked) != 1 || strings.Count(checked[0], body) != 1 || outcome.PromptInjection.Passed != 1 {
		t.Fatalf("expected the complete text to be screened once: %v, %+v", err, outcome.PromptInjection)
	}
	if outcome.Result.Base64 != dl.result.Base64 || !outcome.Result.Truncated || outcome.Result.Markdown != preview {
		t.Fatal("expected the full file and a truncated preview")
	}
	sg := &stubSafeguard{errFor: map[string]error{tail: errors.New("unavailable")}}
	for _, raw := range []string{body, "invalid\xff", "embedded\x00null"} {
		dl.result = buildDownloadResult(targetURL, targetURL, "text/csv; charset=utf-8", "preview", []byte(raw))
		outcome, err := NewService(nil, dl, sg, nil).Download(t.Context(), targetURL, opts, 0)
		if !errors.Is(err, ErrInjectionCheckUnavailable) || outcome != (DownloadOutcome{}) {
			t.Fatalf("returned an incompletely screened text file: %v, %+v", err, outcome.PromptInjection)
		}
	}
}

func TestDownload_ExplicitOptOutChecksNothing(t *testing.T) {
	const targetURL = "https://example.com/data.csv"
	downloader := &stubDownloader{
		result: buildDownloadResult(targetURL, targetURL, "text/csv", "", []byte("bad instructions")),
	}
	sg := &recordingSafeguard{blocked: map[string]string{"bad instructions": "injection"}}
	service := NewService(nil, downloader, sg, nil)

	outcome, err := service.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: false}, 1024)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(sg.snapshot()) != 0 {
		t.Fatalf("expected no safeguard calls when disabled, got %v", sg.snapshot())
	}
	if downloader.lastOpts.MaxBytes != 1024 {
		t.Fatalf("expected maxBytes=1024 forwarded, got %d", downloader.lastOpts.MaxBytes)
	}
	if outcome.Result.Status != fetch.FetchStatusCompleted || outcome.Result.InjectionCheck != safeguard.InjectionStatusDisabled {
		t.Fatalf("expected completed download with disabled injection_check, got %+v", outcome.Result)
	}
	if outcome.PromptInjection.Status != safeguard.InjectionStatusDisabled {
		t.Fatalf("summary = %+v, want disabled", outcome.PromptInjection)
	}
}

func TestDownload_SynthesizesFromLegacyFetcher(t *testing.T) {
	const targetURL = "https://example.com/notes.md"
	const body = "# Research Notes\nPrimary figures."
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: targetURL, Status: fetch.FetchStatusCompleted, Content: body},
		},
	}
	service := NewService(nil, fetcher, &stubSafeguard{}, nil)

	outcome, err := service.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: true}, 0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	decoded, err := base64.StdEncoding.DecodeString(outcome.Result.Base64)
	if err != nil || string(decoded) != body {
		t.Fatalf("unexpected synthesized payload: %q (err=%v)", string(decoded), err)
	}
	sum := sha256.Sum256([]byte(body))
	if outcome.Result.SHA256 != hex.EncodeToString(sum[:]) || outcome.Result.SizeBytes != len(body) || outcome.Result.InjectionCheck != safeguard.InjectionStatusPassed {
		t.Fatalf("unexpected synthesized metadata: %+v", outcome.Result)
	}

	tooLarge, err := service.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: true}, 5)
	if err != nil {
		t.Fatalf("unexpected error on oversized synthesized download: %v", err)
	}
	if tooLarge.Result.Status != fetch.FetchStatusFailed || tooLarge.Result.Error != fetch.DownloadTooLargeError || tooLarge.Result.Base64 != "" {
		t.Fatalf("expected synthesized download to enforce maxBytes, got %+v", tooLarge.Result)
	}

	truncatedFetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: targetURL, Status: fetch.FetchStatusCompleted, Content: body, Truncated: true},
		},
	}
	truncatedService := NewService(nil, truncatedFetcher, &stubSafeguard{}, nil)
	truncatedOutcome, err := truncatedService.Download(context.Background(), targetURL, Options{InjectionCheckEnabled: true}, 0)
	if err != nil {
		t.Fatalf("unexpected error on truncated synthesized download: %v", err)
	}
	if truncatedOutcome.Result.Status != fetch.FetchStatusFailed || truncatedOutcome.Result.Error != fetch.DownloadTooLargeError || truncatedOutcome.Result.Base64 != "" || truncatedOutcome.Result.SHA256 != "" {
		t.Fatalf("expected truncated fallback fetch to fail closed instead of hashing partial content, got %+v", truncatedOutcome.Result)
	}
}
