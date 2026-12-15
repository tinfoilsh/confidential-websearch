package tools

import (
	"bytes"
	"context"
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
	if err == nil {
		t.Fatal("expected PII redaction failure")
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
		{name: "local test mode without redactor", enabled: true},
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
	if err != nil {
		t.Fatalf("unexpected search error: %v", err)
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
	if err != nil {
		t.Fatalf("unexpected fetch error: %v", err)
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

func TestSearch_FailOpenVsFailClosedOnPartialClassifierOutage(t *testing.T) {
	searcher := &stubSearcher{
		results: []search.Result{
			{Title: "Good", URL: "https://example.com/a", Content: "clean"},
			{Title: "Flaky", URL: "https://example.com/b", Content: "timeout-target"},
		},
	}
	sg := &stubSafeguard{errFor: map[string]error{"timeout-target": errors.New("timeout")}}
	service := NewService(searcher, nil, sg, nil)

	openOutcome, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true, InjectionCheckFailClosed: false})
	if err != nil {
		t.Fatalf("fail-open returned unexpected error: %v", err)
	}
	if len(openOutcome.Results) != 2 {
		t.Fatalf("expected 2 results in fail-open mode, got %d", len(openOutcome.Results))
	}
	if openOutcome.Results[0].InjectionCheck != safeguard.InjectionStatusPassed || openOutcome.Results[1].InjectionCheck != safeguard.InjectionStatusUnchecked {
		t.Fatalf("unexpected per-result check statuses: %+v", openOutcome.Results)
	}
	wantPartial := safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusPartial, Passed: 1, Unchecked: 1}
	if openOutcome.PromptInjection != wantPartial {
		t.Fatalf("summary = %+v, want %+v", openOutcome.PromptInjection, wantPartial)
	}

	closedOutcome, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true, InjectionCheckFailClosed: true})
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if len(closedOutcome.Results) != 0 {
		t.Fatalf("fail-closed must not return any results, got %+v", closedOutcome.Results)
	}
}

func TestFetchDetailed_FailOpenVsFailClosedOnPartialClassifierOutage(t *testing.T) {
	fetcher := &stubFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "clean"},
			{URL: "https://example.com/b", Status: fetch.FetchStatusCompleted, Content: "timeout-target"},
		},
	}
	sg := &stubSafeguard{errFor: map[string]error{"timeout-target": errors.New("timeout")}}
	service := NewService(nil, fetcher, sg, nil)

	openOutcome, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a", "https://example.com/b"}, Options{
		InjectionCheckEnabled:    true,
		InjectionCheckFailClosed: false,
	})
	if err != nil {
		t.Fatalf("fail-open returned unexpected error: %v", err)
	}
	if openOutcome.Results[0].InjectionCheck != safeguard.InjectionStatusPassed || openOutcome.Results[1].InjectionCheck != safeguard.InjectionStatusUnchecked {
		t.Fatalf("unexpected per-url statuses: %+v", openOutcome.Results)
	}
	wantPartial := safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusPartial, Passed: 1, Unchecked: 1}
	if openOutcome.PromptInjection != wantPartial {
		t.Fatalf("summary = %+v, want %+v", openOutcome.PromptInjection, wantPartial)
	}

	closedOutcome, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a", "https://example.com/b"}, Options{
		InjectionCheckEnabled:    true,
		InjectionCheckFailClosed: true,
	})
	if !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if len(closedOutcome.Results) != 0 {
		t.Fatalf("fail-closed must not return any results, got %+v", closedOutcome.Results)
	}
}

func TestFailClosedWithoutSafeguardFails(t *testing.T) {
	service := NewService(&stubSearcher{}, &stubFetcher{}, nil, nil)
	if _, err := service.Search(context.Background(), "topic", Options{InjectionCheckEnabled: true, InjectionCheckFailClosed: true}); !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("search: expected ErrInjectionCheckUnavailable, got %v", err)
	}
	if _, err := service.FetchDetailed(context.Background(), []string{"https://example.com/a"}, Options{InjectionCheckEnabled: true, InjectionCheckFailClosed: true}); !errors.Is(err, ErrInjectionCheckUnavailable) {
		t.Fatalf("fetch: expected ErrInjectionCheckUnavailable, got %v", err)
	}
}
