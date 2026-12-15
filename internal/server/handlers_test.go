package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/tinfoilsh/confidential-websearch/internal/config"
	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
)

type mockSearchProvider struct {
	results   []search.Result
	err       error
	lastQuery string
	lastOpts  search.Options
}

func (m *mockSearchProvider) Search(ctx context.Context, query string, opts search.Options) ([]search.Result, error) {
	m.lastQuery = query
	m.lastOpts = opts
	if m.err != nil {
		return nil, m.err
	}
	if opts.MaxResults < len(m.results) {
		return m.results[:opts.MaxResults], nil
	}
	return m.results, nil
}

func (m *mockSearchProvider) Name() string { return "mock" }

type mockFetcher struct {
	pages   []fetch.FetchedPage
	results []fetch.URLResult
	fetched []string
}

type mockSafeguard struct {
	blocked map[string]string
	err     error
}

func (m *mockSafeguard) Check(ctx context.Context, content string) (*safeguard.CheckResult, error) {
	if m.err != nil {
		return nil, m.err
	}
	for substr := range m.blocked {
		if strings.Contains(content, substr) {
			return &safeguard.CheckResult{Violation: true, Probability: 1}, nil
		}
	}
	return &safeguard.CheckResult{}, nil
}

type mockPIIRedactor struct {
	redacted   map[string]string
	redactions map[string][]safeguard.PIIRedaction
	err        error
	calls      int
}

func (m *mockPIIRedactor) Redact(_ context.Context, content string, _ string, _ http.Header) (safeguard.PIIRedactionResult, error) {
	m.calls++
	if m.err != nil {
		return safeguard.PIIRedactionResult{}, m.err
	}
	if redacted, ok := m.redacted[content]; ok {
		return safeguard.PIIRedactionResult{Text: redacted, Redactions: m.redactions[content]}, nil
	}
	return safeguard.PIIRedactionResult{Text: content}, nil
}

func (m *mockFetcher) FetchURLs(ctx context.Context, urls []string) []fetch.FetchedPage {
	m.fetched = append(m.fetched, urls...)
	if m.pages != nil {
		return m.pages
	}
	var result []fetch.FetchedPage
	for _, u := range urls {
		result = append(result, fetch.FetchedPage{URL: u, Content: "# Content from " + u})
	}
	return result
}

func (m *mockFetcher) FetchURLResults(ctx context.Context, urls []string) []fetch.URLResult {
	m.fetched = append(m.fetched, urls...)
	if m.results != nil {
		return m.results
	}

	results := make([]fetch.URLResult, 0, len(urls))
	for _, u := range urls {
		results = append(results, fetch.URLResult{
			URL:     u,
			Status:  fetch.FetchStatusCompleted,
			Content: "# Content from " + u,
		})
	}
	return results
}

func TestSearchHandler_Success(t *testing.T) {
	searcher := &mockSearchProvider{
		results: []search.Result{
			{Title: "Result 1", URL: "https://example.com/1", Content: "Content 1"},
			{Title: "Result 2", URL: "https://example.com/2", Content: "Content 2"},
		},
	}
	cfg := &config.Config{}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, cfg, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test query"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(result.Results))
	}
	if result.Results[0].Title != "Result 1" {
		t.Errorf("expected 'Result 1', got '%s'", result.Results[0].Title)
	}
}

func TestSearchHandler_EmptyQuery(t *testing.T) {
	svc := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: ""})
	if err == nil {
		t.Fatal("expected error for empty query")
	}
}

func TestSearchHandler_SearchError(t *testing.T) {
	const providerDetail = "provider-secret-sentinel"
	searcher := &mockSearchProvider{err: fmt.Errorf("%s", providerDetail)}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	callResult, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test"})
	if err != nil || callResult == nil || !callResult.IsError {
		t.Fatalf("expected MCP tool error, got %+v, %v", callResult, err)
	}
	message := callResult.Content[0].(*mcp.TextContent).Text
	if message != searchProviderError || strings.Contains(message, providerDetail) {
		t.Fatalf("expected sanitized error, got %q", message)
	}
}

func TestSearchHandler_ForwardsMaxResults(t *testing.T) {
	var results []search.Result
	for i := 0; i < 25; i++ {
		results = append(results, search.Result{Title: fmt.Sprintf("Result %d", i)})
	}
	searcher := &mockSearchProvider{results: results}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test", MaxResults: 30})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 25 {
		t.Errorf("expected 25 results (all available), got %d", len(result.Results))
	}
}

func TestSearchHandler_RejectsInvalidMaxResults(t *testing.T) {
	service := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(service, &config.Config{}, nil)

	tests := []struct {
		maxResults int
		wantError  string
	}{
		{maxResults: -1, wantError: "must be non-negative"},
		{maxResults: tools.MaxSearchResults + 1, wantError: "must not exceed"},
	}
	for _, test := range tests {
		_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
			Query:      "test",
			MaxResults: test.maxResults,
		})
		if err == nil {
			t.Fatalf("expected max_results=%d to be rejected", test.maxResults)
		}
		if !strings.Contains(err.Error(), test.wantError) {
			t.Fatalf("expected error containing %q, got %q", test.wantError, err)
		}
	}
}

func TestSearchHandler_PIICheckDisabled(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "Result"}}}

	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{EnablePIICheck: false}, nil)
	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 1 {
		t.Errorf("expected 1 result, got %d", len(result.Results))
	}
}

func TestSearchHandler_InjectionCheckEnabled(t *testing.T) {
	searcher := &mockSearchProvider{
		results: []search.Result{
			{Title: "Safe", URL: "https://example.com/safe", Content: "safe"},
			{Title: "Unsafe", URL: "https://example.com/unsafe", Content: "unsafe"},
		},
	}
	svc := tools.NewService(searcher, nil, &mockSafeguard{
		blocked: map[string]string{"unsafe": "prompt injection detected"},
	}, nil)
	handler := newSearchHandler(svc, &config.Config{EnableSearchInjectionCheck: true}, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 1 {
		t.Fatalf("expected one filtered result, got %d", len(result.Results))
	}
	if result.Results[0].Title != "Safe" {
		t.Fatalf("expected safe result to remain, got %q", result.Results[0].Title)
	}
}

func TestSearchHandler_ForwardsUserLocationAndAllowedDomains(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r"}}}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:               "news",
		UserLocationCountry: " gb ",
		AllowedDomains:      []string{"BBC.co.uk", "bbc.co.uk", " theguardian.com "},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.lastOpts.UserLocationCountry != "GB" {
		t.Fatalf("expected user_location_country GB, got %q", searcher.lastOpts.UserLocationCountry)
	}
	expected := []string{"bbc.co.uk", "theguardian.com"}
	if !stringSlicesEqual(searcher.lastOpts.AllowedDomains, expected) {
		t.Fatalf("expected allowed_domains %v, got %v", expected, searcher.lastOpts.AllowedDomains)
	}
}

func TestSearchHandler_ForwardsContentModeAndMaxContentChars(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r"}}}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:           "test",
		ContentMode:     "text",
		MaxContentChars: 2500,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.lastOpts.ContentMode != search.ContentModeText {
		t.Fatalf("expected content_mode=text forwarded, got %q", searcher.lastOpts.ContentMode)
	}
	if searcher.lastOpts.MaxContentCharacters != 2500 {
		t.Fatalf("expected max_content_chars=2500 forwarded, got %d", searcher.lastOpts.MaxContentCharacters)
	}
}

func TestSearchHandler_ContentModeDefault(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r"}}}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "test"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if searcher.lastOpts.ContentMode != search.ContentModeHighlights {
		t.Fatalf("expected default content_mode=highlights, got %q", searcher.lastOpts.ContentMode)
	}
	if searcher.lastOpts.MaxContentCharacters != 700 {
		t.Fatalf("expected default max_content_chars=700, got %d", searcher.lastOpts.MaxContentCharacters)
	}
}

func TestSearchHandler_ForwardsNewExaKnobs(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r"}}}
	svc := tools.NewService(searcher, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:              "test",
		ExcludedDomains:    []string{"Aggregator.Example", " spam.example "},
		Category:           "news",
		StartPublishedDate: "2024-01-01",
		EndPublishedDate:   "2024-12-31T23:59:59Z",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	expected := []string{"aggregator.example", "spam.example"}
	if !stringSlicesEqual(searcher.lastOpts.ExcludedDomains, expected) {
		t.Errorf("expected excluded_domains %v, got %v", expected, searcher.lastOpts.ExcludedDomains)
	}
	if searcher.lastOpts.Category != search.CategoryNews {
		t.Errorf("expected category 'news', got %q", searcher.lastOpts.Category)
	}
	if searcher.lastOpts.StartPublishedDate != "2024-01-01T00:00:00Z" {
		t.Errorf("expected normalized start date, got %q", searcher.lastOpts.StartPublishedDate)
	}
	if searcher.lastOpts.EndPublishedDate != "2024-12-31T23:59:59Z" {
		t.Errorf("expected end date preserved, got %q", searcher.lastOpts.EndPublishedDate)
	}
}

func TestSearchHandler_InvalidCategory(t *testing.T) {
	svc := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:    "test",
		Category: "sports",
	})
	if err == nil {
		t.Fatal("expected error for invalid category")
	}
}

func TestSearchHandler_InvalidDate(t *testing.T) {
	svc := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:              "test",
		StartPublishedDate: "not-a-date",
	})
	if err == nil {
		t.Fatal("expected error for invalid start_published_date")
	}
}

func TestSearchHandler_CategoryIncompatibleFilters(t *testing.T) {
	svc := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:              "test",
		Category:           "company",
		StartPublishedDate: "2024-01-01",
	})
	if err == nil {
		t.Fatal("expected error: company category does not support date filters")
	}

	_, _, err = handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:           "test",
		Category:        "people",
		ExcludedDomains: []string{"foo.example"},
	})
	if err == nil {
		t.Fatal("expected error: people category does not support excluded_domains")
	}
}

func TestSearchHandler_InvalidContentMode(t *testing.T) {
	svc := tools.NewService(&mockSearchProvider{}, nil, nil, nil)
	handler := newSearchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{
		Query:       "test",
		ContentMode: "summary",
	})
	if err == nil {
		t.Fatal("expected error for invalid content_mode")
	}
}

func TestFetchHandler_EmptyURLs(t *testing.T) {
	realFetcher := fetch.NewContextDevFetcher("test-key")
	svc := tools.NewService(nil, realFetcher, nil, nil)
	handler := newFetchHandler(svc, &config.Config{}, nil)

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{URLs: []string{}})
	if err == nil {
		t.Fatal("expected error for empty URLs")
	}
}

func TestFetchHandler_RejectsTooManyURLs(t *testing.T) {
	service := tools.NewService(nil, &mockFetcher{}, nil, nil)
	handler := newFetchHandler(service, &config.Config{}, nil)
	urls := make([]string, tools.MaxFetchURLs+1)
	for i := range urls {
		urls[i] = fmt.Sprintf("https://example.com/%d", i)
	}

	_, _, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{
		URLs:           urls,
		AllowedDomains: []string{"different.example.com"},
	})
	if err == nil {
		t.Fatalf("expected more than %d URLs to be rejected", tools.MaxFetchURLs)
	}
}

func TestFetchHandler_AllowedDomainsRejectsOutsideHosts(t *testing.T) {
	svc := tools.NewService(nil, &mockFetcher{
		results: []fetch.URLResult{
			{URL: "https://docs.python.org/3/tutorial", Status: fetch.FetchStatusCompleted, Content: "# Tutorial"},
		},
	}, nil, nil)
	handler := newFetchHandler(svc, &config.Config{}, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{
		URLs: []string{
			"https://docs.python.org/3/tutorial",
			"https://evil.example.com/takeover",
		},
		AllowedDomains: []string{"python.org"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 2 {
		t.Fatalf("expected 2 per-url results, got %d", len(result.Results))
	}
	statusByURL := map[string]string{}
	for _, r := range result.Results {
		statusByURL[r.URL] = r.Status
	}
	if statusByURL["https://docs.python.org/3/tutorial"] != fetch.FetchStatusCompleted {
		t.Fatalf("expected allowed URL to be fetched, got %+v", statusByURL)
	}
	if statusByURL["https://evil.example.com/takeover"] != fetch.FetchStatusFailed {
		t.Fatalf("expected out-of-domain URL to be rejected, got %+v", statusByURL)
	}
}

func TestFetchHandler_AllowedDomainsAllRejected(t *testing.T) {
	svc := tools.NewService(nil, &mockFetcher{}, nil, nil)
	handler := newFetchHandler(svc, &config.Config{}, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{
		URLs:           []string{"https://evil.example.com/takeover"},
		AllowedDomains: []string{"python.org"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 1 || result.Results[0].Status != fetch.FetchStatusFailed {
		t.Fatalf("expected single rejected result, got %+v", result.Results)
	}
	if len(result.Pages) != 0 {
		t.Fatalf("expected no pages when all URLs rejected, got %d", len(result.Pages))
	}
}

func TestFetchHandler_ExcludedDomains(t *testing.T) {
	const (
		excludedError = "host is in excluded_domains filter"
		allowedError  = "host is not in allowed_domains filter"
		noHostError   = "no readable host"
	)
	tests := []struct {
		name        string
		args        FetchArgs
		wantFetched []string
		wantErrors  map[string]string
	}{
		{
			name: "exact host is refused",
			args: FetchArgs{
				URLs:            []string{"https://example.com/page"},
				ExcludedDomains: []string{"example.com"},
			},
			wantErrors: map[string]string{"https://example.com/page": excludedError},
		},
		{
			name: "subdomain is refused",
			args: FetchArgs{
				URLs:            []string{"https://docs.example.com/page", "https://a.b.example.com:8443/"},
				ExcludedDomains: []string{"example.com"},
			},
			wantErrors: map[string]string{
				"https://docs.example.com/page": excludedError,
				"https://a.b.example.com:8443/": excludedError,
			},
		},
		{
			name: "other hosts are fetched",
			args: FetchArgs{
				URLs: []string{
					"https://example.org/page",
					"https://notexample.com/page",
					"https://example.com.other.net/page",
					"https://other.net/example.com",
				},
				ExcludedDomains: []string{"example.com"},
			},
			wantFetched: []string{
				"https://example.org/page",
				"https://notexample.com/page",
				"https://example.com.other.net/page",
				"https://other.net/example.com",
			},
		},
		{
			name: "URL must pass both filters",
			args: FetchArgs{
				URLs: []string{
					"https://docs.python.org/3/tutorial",
					"https://bugs.python.org/issue1",
					"https://evil.example.com/takeover",
				},
				AllowedDomains:  []string{"python.org"},
				ExcludedDomains: []string{"bugs.python.org"},
			},
			wantFetched: []string{"https://docs.python.org/3/tutorial"},
			wantErrors: map[string]string{
				"https://bugs.python.org/issue1":    excludedError,
				"https://evil.example.com/takeover": allowedError,
			},
		},
		{
			name: "domains and hosts are normalized",
			args: FetchArgs{
				URLs:            []string{"https://Docs.Example.COM/page", " https://example.com/page ", "https://example.org/page"},
				ExcludedDomains: []string{" Example.com "},
			},
			wantFetched: []string{"https://example.org/page"},
			wantErrors: map[string]string{
				"https://Docs.Example.COM/page": excludedError,
				" https://example.com/page ":    excludedError,
			},
		},
		{
			name: "fully qualified host is refused",
			args: FetchArgs{
				URLs:            []string{"https://example.com./page"},
				ExcludedDomains: []string{"example.com"},
			},
			wantErrors: map[string]string{"https://example.com./page": excludedError},
		},
		{
			name: "fully qualified exclusion is applied",
			args: FetchArgs{
				URLs:            []string{"https://example.com/page", "https://docs.example.com/page"},
				ExcludedDomains: []string{"example.com."},
			},
			wantErrors: map[string]string{
				"https://example.com/page":      excludedError,
				"https://docs.example.com/page": excludedError,
			},
		},
		{
			name: "URL without a host is refused",
			args: FetchArgs{
				URLs:            []string{"example.com/page"},
				ExcludedDomains: []string{"example.com"},
			},
			wantErrors: map[string]string{"example.com/page": noHostError},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fetcher := &mockFetcher{}
			svc := tools.NewService(nil, fetcher, nil, nil)
			handler := newFetchHandler(svc, &config.Config{}, nil)

			_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, tc.args)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !stringSlicesEqual(fetcher.fetched, tc.wantFetched) {
				t.Fatalf("expected fetcher to receive %v, got %v", tc.wantFetched, fetcher.fetched)
			}
			if len(result.Results) != len(tc.args.URLs) {
				t.Fatalf("expected one result per URL, got %+v", result.Results)
			}
			resultByURL := map[string]fetch.URLResult{}
			for _, r := range result.Results {
				resultByURL[r.URL] = r
			}
			for _, rawURL := range tc.args.URLs {
				got := resultByURL[rawURL]
				wantError, refused := tc.wantErrors[rawURL]
				if !refused {
					if got.Status != fetch.FetchStatusCompleted {
						t.Errorf("expected %q to be fetched, got %+v", rawURL, got)
					}
					continue
				}
				if got.Status != fetch.FetchStatusFailed || !strings.Contains(got.Error, wantError) {
					t.Errorf("expected %q to fail with %q, got %+v", rawURL, wantError, got)
				}
			}
			if len(result.Pages) != len(tc.wantFetched) {
				t.Fatalf("expected %d pages, got %+v", len(tc.wantFetched), result.Pages)
			}
		})
	}
}

func TestHostAllowed(t *testing.T) {
	cases := []struct {
		url      string
		allowed  []string
		expected bool
	}{
		{"https://python.org/about", []string{"python.org"}, true},
		{"https://docs.python.org/tutorial", []string{"python.org"}, true},
		{"https://python.org.attacker.com", []string{"python.org"}, false},
		{"https://evil.example.com", []string{"python.org"}, false},
		{"https://api.bbc.co.uk/news", []string{"bbc.co.uk"}, true},
		{"not a url", []string{"python.org"}, false},
	}
	for _, tc := range cases {
		got := hostAllowed(tc.url, tc.allowed)
		if got != tc.expected {
			t.Errorf("hostAllowed(%q, %v) = %v, want %v", tc.url, tc.allowed, got, tc.expected)
		}
	}
}

func TestResolveSafetyFlag(t *testing.T) {
	cases := []struct {
		name     string
		header   string
		fallback bool
		want     bool
	}{
		{"absent header uses fallback true", "", true, true},
		{"absent header uses fallback false", "", false, false},
		{"header true overrides fallback false", "true", false, true},
		{"header false overrides fallback true", "false", true, false},
		{"header 1 overrides fallback false", "1", false, true},
		{"header 0 overrides fallback true", "0", true, false},
		{"malformed header falls back", "maybe", true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/mcp", nil)
			if tc.header != "" {
				req.Header.Set(headerPIICheck, tc.header)
			}
			got := resolveSafetyFlag(req, headerPIICheck, tc.fallback)
			if got != tc.want {
				t.Errorf("resolveSafetyFlag header=%q fallback=%v = %v, want %v", tc.header, tc.fallback, got, tc.want)
			}
		})
	}
}

func TestSearchHandler_HeaderOverridesEnvDefaults(t *testing.T) {
	const email = "john@example.com"
	const redactedQuery = "hiking trails"
	const query = email + " " + redactedQuery
	wantRedaction := safeguard.PIIRedaction{Type: "private_email", Start: 0, End: len(email)}
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r", URL: "https://example.com/r", Content: "ok"}}}
	redactor := &mockPIIRedactor{
		redacted: map[string]string{query: redactedQuery},
		redactions: map[string][]safeguard.PIIRedaction{
			query: {wantRedaction},
		},
	}
	svc := tools.NewService(searcher, nil, nil, redactor)

	req := httptest.NewRequest(http.MethodPost, "/mcp", nil)
	req.Header.Set(headerPIICheck, "true")
	req.Header.Set(headerInjectionCheck, "false")

	handler := newSearchHandler(svc, &config.Config{EnablePIICheck: false, EnableSearchInjectionCheck: true}, req)
	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: query})
	if err != nil {
		t.Fatalf("unexpected search error: %v", err)
	}
	if searcher.lastQuery != redactedQuery {
		t.Fatalf("expected redacted search query, got %q", searcher.lastQuery)
	}
	if !result.PIIChecked || !result.PIIMasked || len(result.PIIRedactions) != 1 {
		t.Fatalf("expected check and masking metadata, got %+v", result)
	}
	if result.PIIRedactions[0] != wantRedaction {
		t.Fatalf("got redaction %+v, want %+v", result.PIIRedactions[0], wantRedaction)
	}
}

func TestSearchHandler_AbsentHeadersFallBackToEnv(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "r", URL: "https://example.com/r", Content: "ok"}}}
	svc := tools.NewService(searcher, nil, &mockSafeguard{
		blocked: map[string]string{"john@example.com": "email detected"},
	}, nil)

	req := httptest.NewRequest(http.MethodPost, "/mcp", nil)

	handler := newSearchHandler(svc, &config.Config{EnablePIICheck: false, EnableSearchInjectionCheck: false}, req)
	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, SearchArgs{Query: "john@example.com"})
	if err != nil {
		t.Fatalf("unexpected error when both env defaults off and no header present: %v", err)
	}
	if len(result.Results) != 1 {
		t.Fatalf("expected 1 result when PII check disabled, got %d", len(result.Results))
	}
}

func stringSlicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestFetchHandler_PreservesPerURLResultsInOrder(t *testing.T) {
	svc := tools.NewService(nil, &mockFetcher{
		results: []fetch.URLResult{
			{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "# A"},
			{URL: "https://example.com/b", Status: fetch.FetchStatusFailed, Error: "blocked"},
			{URL: "https://example.com/c", Status: fetch.FetchStatusCompleted, Content: "# C"},
		},
	}, nil, nil)
	handler := newFetchHandler(svc, &config.Config{}, nil)

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{
		URLs: []string{"https://example.com/a", "https://example.com/b", "https://example.com/c"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 3 {
		t.Fatalf("expected 3 per-url results, got %d", len(result.Results))
	}
	if result.Results[1].URL != "https://example.com/b" || result.Results[1].Status != fetch.FetchStatusFailed {
		t.Fatalf("expected second result to preserve failed URL ordering, got %+v", result.Results[1])
	}
	if len(result.Pages) != 2 {
		t.Fatalf("expected successful pages to remain available, got %d", len(result.Pages))
	}
	if result.Pages[0].URL != "https://example.com/a" || result.Pages[1].URL != "https://example.com/c" {
		t.Fatalf("expected successful pages to preserve order, got %+v", result.Pages)
	}
}

func TestMCPServer_ToolDiscovery(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{
		Name:    "test-websearch",
		Version: "test",
	}, nil)

	searcher := &mockSearchProvider{results: []search.Result{{Title: "Test"}}}
	cfg := &config.Config{}
	svc := tools.NewService(searcher, fetch.NewContextDevFetcher("test"), nil, nil)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "search",
		Description: "Search the web",
	}, newSearchHandler(svc, cfg, nil))

	mcp.AddTool(server, &mcp.Tool{
		Name:        "fetch",
		Description: "Fetch web pages",
	}, newFetchHandler(svc, cfg, nil))

	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "v1"}, nil)
	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	go server.Connect(context.Background(), serverTransport, nil)

	session, err := client.Connect(context.Background(), clientTransport, nil)
	if err != nil {
		t.Fatalf("failed to connect: %v", err)
	}
	defer session.Close()

	result, err := session.ListTools(context.Background(), &mcp.ListToolsParams{})
	if err != nil {
		t.Fatalf("failed to list tools: %v", err)
	}

	if len(result.Tools) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(result.Tools))
	}

	toolNames := make(map[string]bool)
	for _, tool := range result.Tools {
		toolNames[tool.Name] = true
	}
	if !toolNames["search"] {
		t.Error("missing 'search' tool")
	}
	if !toolNames["fetch"] {
		t.Error("missing 'fetch' tool")
	}
}

func TestMCPServer_SearchToolCall(t *testing.T) {
	searcher := &mockSearchProvider{
		results: []search.Result{
			{
				Title:         "Go Programming",
				URL:           "https://go.dev",
				Content:       "The Go programming language",
				PublishedDate: "2026-08-10",
				Author:        "The Go Authors",
			},
		},
	}
	cfg := &config.Config{}
	svc := tools.NewService(searcher, nil, nil, nil)

	server := NewMCPServer(svc, cfg, config.ToolDescriptions{}, nil, "test", nil)
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "v1"}, nil)
	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	go server.Connect(context.Background(), serverTransport, nil)

	session, err := client.Connect(context.Background(), clientTransport, nil)
	if err != nil {
		t.Fatalf("failed to connect: %v", err)
	}
	defer session.Close()

	// The fixture describes the caller's expectations. MCP accepts type and
	// max_age_hours but ignores both, so the provider always gets the same options.
	type legacySearchArgs struct {
		Query string `json:"query"`
		Type  string `json:"type"`
		// MaxAgeHours controls Exa's livecrawl cache. Nil = Exa default (livecrawl
		// only when no cache exists); pointer to 0 = force livecrawl every time;
		// pointer to -1 = never livecrawl (cache-only).
		MaxAgeHours *int `json:"max_age_hours,omitempty"`
	}
	const query = "golang"
	plain, err := session.CallTool(t.Context(), &mcp.CallToolParams{
		Name:      "search",
		Arguments: SearchArgs{Query: query},
	})
	if err != nil || plain.IsError {
		t.Fatalf("plain search failed: %v, %v", err, plain)
	}
	if plainStructured, _ := plain.StructuredContent.(map[string]any); plainStructured["ignored_arguments"] != nil {
		t.Fatalf("a search using only accepted arguments must not list ignored ones, got %#v", plainStructured["ignored_arguments"])
	}
	wantOpts := searcher.lastOpts
	zero := 0
	result, err := session.CallTool(context.Background(), &mcp.CallToolParams{
		Name: "search",
		Arguments: legacySearchArgs{
			Query:       query,
			Type:        "fast", // Use fast type to guarantee ZDR (Exa maintains the index)
			MaxAgeHours: &zero,
		},
	})
	if err != nil {
		t.Fatalf("failed to call search tool: %v", err)
	}

	if result.IsError {
		t.Fatalf("tool returned error: %v", result.Content)
	}
	if !reflect.DeepEqual(searcher.lastOpts, wantOpts) {
		t.Fatalf("legacy arguments changed provider options: got %+v, want %+v", searcher.lastOpts, wantOpts)
	}

	if len(result.Content) == 0 {
		t.Fatal("expected content in result")
	}
	structured, _ := result.StructuredContent.(map[string]any)
	if ignored := structured["ignored_arguments"]; !reflect.DeepEqual(ignored, []any{"max_age_hours", "type"}) {
		t.Fatalf("expected the legacy arguments to be listed as ignored, got %#v", ignored)
	}
	results, _ := structured["results"].([]any)
	if len(results) != 1 {
		t.Fatalf("expected one structured result, got %#v", result.StructuredContent)
	}
	first, _ := results[0].(map[string]any)
	if first["author"] != "The Go Authors" {
		t.Fatalf("expected structured author metadata, got %#v", first)
	}
	if first["published_date"] != "2026-08-10" {
		t.Fatalf("expected structured publication date, got %#v", first)
	}
}

// Arguments are matched by exact name, so one that differs from an accepted
// argument only in case is not applied, and is listed as ignored.
func TestMCPServer_SearchIgnoresArgumentsInAnotherCase(t *testing.T) {
	searcher := &mockSearchProvider{results: []search.Result{{Title: "Go", URL: "https://go.dev"}}}
	server := NewMCPServer(tools.NewService(searcher, nil, nil, nil), &config.Config{}, config.ToolDescriptions{}, nil, "test", nil)
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "v1"}, nil)
	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	go server.Connect(context.Background(), serverTransport, nil)
	session, err := client.Connect(context.Background(), clientTransport, nil)
	if err != nil {
		t.Fatalf("failed to connect: %v", err)
	}
	defer session.Close()

	result, err := session.CallTool(t.Context(), &mcp.CallToolParams{
		Name:      "search",
		Arguments: map[string]any{"query": "golang", "MAX_RESULTS": 3},
	})
	if err != nil || result.IsError {
		t.Fatalf("search failed: %v, %v", err, result)
	}
	if searcher.lastOpts.MaxResults == 3 {
		t.Fatalf("MAX_RESULTS must not set max_results, got provider options %+v", searcher.lastOpts)
	}
	if structured, _ := result.StructuredContent.(map[string]any); !reflect.DeepEqual(structured["ignored_arguments"], []any{"MAX_RESULTS"}) {
		t.Fatalf("expected MAX_RESULTS to be listed as ignored, got %#v", structured["ignored_arguments"])
	}
}

func TestMCPServer_FetchListsIgnoredArguments(t *testing.T) {
	svc := tools.NewService(nil, &mockFetcher{
		results: []fetch.URLResult{{URL: "https://example.com/a", Status: fetch.FetchStatusCompleted, Content: "# A"}},
	}, nil, nil)
	server := NewMCPServer(svc, &config.Config{}, config.ToolDescriptions{}, nil, "test", nil)
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "v1"}, nil)
	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	go server.Connect(context.Background(), serverTransport, nil)
	session, err := client.Connect(context.Background(), clientTransport, nil)
	if err != nil {
		t.Fatalf("failed to connect: %v", err)
	}
	defer session.Close()

	result, err := session.CallTool(t.Context(), &mcp.CallToolParams{
		Name:      "fetch",
		Arguments: map[string]any{"urls": []string{"https://example.com/a"}, "timeout": 30, "render_js": true},
	})
	if err != nil || result.IsError {
		t.Fatalf("fetch failed: %v, %v", err, result)
	}
	structured, _ := result.StructuredContent.(map[string]any)
	if ignored := structured["ignored_arguments"]; !reflect.DeepEqual(ignored, []any{"render_js", "timeout"}) {
		t.Fatalf("expected the unknown arguments to be listed as ignored, got %#v", ignored)
	}
	if results, _ := structured["results"].([]any); len(results) != 1 {
		t.Fatalf("ignored arguments must not change the fetch, got %#v", structured["results"])
	}
}

func TestMCPHTTP_PIIRedactionMetadata(t *testing.T) {
	const email = "john@example.com"
	const query = email + " hiking trails"
	const safeQuery = "hiking trails"
	const privateError = "privacy provider failure with " + email
	span := safeguard.PIIRedaction{Type: "private_email", Start: 0, End: len(email)}
	tests := []struct {
		name         string
		header       string
		fallback     bool
		query        string
		redacted     string
		masked       bool
		checked      bool
		unconfigured bool
		fail         bool
	}{
		{name: "true overrides disabled default", header: "true", query: query, redacted: safeQuery, masked: true, checked: true},
		{name: "false overrides enabled default", header: "false", fallback: true, query: query},
		{name: "absent uses enabled default", fallback: true, query: query, redacted: safeQuery, masked: true, checked: true},
		{name: "absent uses disabled default", query: query},
		{name: "malformed uses enabled default", header: "maybe", fallback: true, query: query, redacted: safeQuery, masked: true, checked: true},
		{name: "no masks still reports check", header: "true", query: "John Smith hiking trails", redacted: "John Smith hiking trails", checked: true},
		{name: "entire query removed", header: "true", query: email, masked: true, checked: true},
		{name: "only whitespace remains", header: "true", query: email, redacted: " ", masked: true, checked: true},
		{name: "missing local redactor fails the search", header: "true", query: query, unconfigured: true, fail: true},
		{name: "failure stops provider without exposing details", header: "true", query: query, fail: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			searcher := &mockSearchProvider{results: []search.Result{{Title: "Trail guide"}}}
			redactor := &mockPIIRedactor{
				redacted:   map[string]string{tc.query: tc.redacted},
				redactions: map[string][]safeguard.PIIRedaction{},
			}
			if tc.masked {
				redactor.redactions[tc.query] = []safeguard.PIIRedaction{span}
			}
			if tc.fail {
				redactor.err = errors.New(privateError)
			}
			var configured safeguard.PIIRedactor = redactor
			if tc.unconfigured {
				configured = nil
			}
			svc := tools.NewService(searcher, nil, nil, configured)
			handler := mcp.NewStreamableHTTPHandler(func(r *http.Request) *mcp.Server {
				return NewMCPServer(svc, &config.Config{EnablePIICheck: tc.fallback}, config.ToolDescriptions{}, nil, "test", r)
			}, &mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true})
			body, err := json.Marshal(map[string]any{
				"jsonrpc": "2.0", "id": 1, "method": "tools/call",
				"params": map[string]any{"name": "search", "arguments": SearchArgs{Query: tc.query}},
			})
			if err != nil {
				t.Fatal(err)
			}
			req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(string(body)))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Accept", "application/json, text/event-stream")
			if tc.header != "" {
				req.Header.Set(headerPIICheck, tc.header)
			}
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, req)
			if response.Code != http.StatusOK {
				t.Fatalf("HTTP %d: %s", response.Code, response.Body.String())
			}
			var envelope struct {
				Result mcp.CallToolResult `json:"result"`
				Error  json.RawMessage    `json:"error"`
			}
			if err := json.Unmarshal(response.Body.Bytes(), &envelope); err != nil {
				t.Fatal(err)
			}
			if len(envelope.Error) > 0 {
				t.Fatalf("unexpected protocol error: %s", envelope.Error)
			}
			result := envelope.Result
			if result.IsError != tc.fail {
				t.Fatalf("unexpected tool result: %s", response.Body.String())
			}
			if strings.Contains(response.Body.String(), email) || strings.Contains(response.Body.String(), privateError) {
				t.Fatalf("response echoed sensitive text: %s", response.Body.String())
			}
			if tc.fail {
				wantCalls := 1
				if tc.unconfigured {
					wantCalls = 0
				}
				if searcher.lastQuery != "" || redactor.calls != wantCalls {
					t.Fatal("PII failure must stop search after running the check")
				}
				if len(result.Content) != 1 || result.Content[0].(*mcp.TextContent).Text != piiUnavailableError {
					t.Fatalf("expected sanitized tool error, got %+v", result.Content)
				}
				return
			}
			structured, ok := result.StructuredContent.(map[string]any)
			if !ok || structured["pii_checked"] != tc.checked || structured["pii_masked"] != tc.masked {
				t.Fatalf("incorrect PII flags: %#v", result.StructuredContent)
			}
			redactions, ok := structured["pii_redactions"].([]any)
			if !ok {
				t.Fatalf("expected redaction array, got %#v", structured["pii_redactions"])
			}
			if tc.masked {
				want := map[string]any{"type": span.Type, "start": float64(span.Start), "end": float64(span.End)}
				if len(redactions) != 1 || !reflect.DeepEqual(redactions[0], want) {
					t.Fatalf("incorrect removed spans: %#v", redactions)
				}
			} else if len(redactions) != 0 {
				t.Fatalf("expected no redactions, got %#v", redactions)
			}
			wantQuery := tc.query
			if tc.checked {
				wantQuery = tc.redacted
				if structured["redacted_query"] != tc.redacted || redactor.calls != 1 {
					t.Fatalf("check did not return its sanitized query: %#v", structured)
				}
			} else if _, present := structured["redacted_query"]; present || redactor.calls != 0 {
				t.Fatal("unchecked query must not be echoed as redacted")
			}
			if strings.TrimSpace(wantQuery) == "" {
				wantQuery = ""
				if results, ok := structured["results"].([]any); !ok || len(results) != 0 {
					t.Fatalf("expected empty result array: %#v", structured["results"])
				}
			}
			if searcher.lastQuery != wantQuery {
				t.Fatalf("provider received %q, want %q", searcher.lastQuery, wantQuery)
			}
			if len(result.Content) != 1 {
				t.Fatalf("expected JSON text content, got %+v", result.Content)
			}
			var textResult map[string]any
			if err := json.Unmarshal([]byte(result.Content[0].(*mcp.TextContent).Text), &textResult); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(textResult, structured) {
				t.Fatalf("text and structured results differ: %#v vs %#v", textResult, structured)
			}
		})
	}
}

func TestMCPHTTP_FetchAppliesExcludedDomains(t *testing.T) {
	const excludedURL = "https://docs.example.com/page"
	const fetchedURL = "https://example.org/page"
	fetcher := &mockFetcher{}
	svc := tools.NewService(nil, fetcher, nil, nil)
	handler := mcp.NewStreamableHTTPHandler(func(r *http.Request) *mcp.Server {
		return NewMCPServer(svc, &config.Config{}, config.ToolDescriptions{}, nil, "test", r)
	}, &mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true})
	body, err := json.Marshal(map[string]any{
		"jsonrpc": "2.0", "id": 1, "method": "tools/call",
		"params": map[string]any{"name": "fetch", "arguments": map[string]any{
			"urls":             []string{excludedURL, fetchedURL},
			"excluded_domains": []string{"example.com"},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(string(body)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, req)
	if response.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", response.Code, response.Body.String())
	}
	var envelope struct {
		Result struct {
			IsError           bool        `json:"isError"`
			StructuredContent FetchResult `json:"structuredContent"`
		} `json:"result"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if len(envelope.Error) > 0 || envelope.Result.IsError {
		t.Fatalf("unexpected error response: %s", response.Body.String())
	}
	if !stringSlicesEqual(fetcher.fetched, []string{fetchedURL}) {
		t.Fatalf("expected only %q to be fetched, got %v", fetchedURL, fetcher.fetched)
	}
	statusByURL := map[string]string{}
	for _, r := range envelope.Result.StructuredContent.Results {
		statusByURL[r.URL] = r.Status
	}
	want := map[string]string{excludedURL: fetch.FetchStatusFailed, fetchedURL: fetch.FetchStatusCompleted}
	if !reflect.DeepEqual(statusByURL, want) {
		t.Fatalf("expected statuses %v, got %v", want, statusByURL)
	}
}

func TestMCPHTTP_ChecksThatAreOnFailClosed(t *testing.T) {
	const targetURL = "https://example.org/page"
	count := 1
	searcher := &mockSearchProvider{results: []search.Result{{Title: "Secret", URL: targetURL, Content: "sensitive-unchecked-text"}}}
	fetcher := &mockFetcher{results: []fetch.URLResult{{URL: targetURL, Status: fetch.FetchStatusCompleted, Content: "sensitive-unchecked-text"}}}
	cfg := &config.Config{EnablePIICheck: true, EnableSearchInjectionCheck: true, EnableFetchInjectionCheck: true}

	serve := func(svc *tools.Service) func(tool string, args map[string]any, headers map[string]string) (mcp.CallToolResult, string) {
		handler := mcp.NewStreamableHTTPHandler(func(r *http.Request) *mcp.Server {
			return NewMCPServer(svc, cfg, config.ToolDescriptions{}, nil, "test", r)
		}, &mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true})
		return func(tool string, args map[string]any, headers map[string]string) (mcp.CallToolResult, string) {
			t.Helper()
			body, err := json.Marshal(map[string]any{
				"jsonrpc": "2.0", "id": 1, "method": "tools/call",
				"params": map[string]any{"name": tool, "arguments": args},
			})
			if err != nil {
				t.Fatal(err)
			}
			req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(string(body)))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Accept", "application/json, text/event-stream")
			for k, v := range headers {
				req.Header.Set(k, v)
			}
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
			}
			var env struct {
				Result mcp.CallToolResult `json:"result"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
				t.Fatal(err)
			}
			return env.Result, rec.Body.String()
		}
	}
	failure := func(t *testing.T, res mcp.CallToolResult, raw, wantCode string) map[string]any {
		t.Helper()
		if !res.IsError {
			t.Fatalf("expected IsError=true, got %s", raw)
		}
		if strings.Contains(raw, "sensitive-unchecked-text") {
			t.Fatalf("unchecked content leaked in a failed response: %s", raw)
		}
		sc, _ := res.StructuredContent.(map[string]any)
		if sc[errorCodeField] != wantCode {
			t.Fatalf("error_code = %v, want %q", sc[errorCodeField], wantCode)
		}
		return sc
	}

	redactor := &receiptRedactor{result: safeguard.PIIRedactionResult{Text: "query", BillableRequests: &count}}
	classifierDown := serve(tools.NewService(searcher, fetcher, &mockSafeguard{err: errors.New("classifier down")}, redactor))

	t.Run("a search the classifier cannot screen fails and keeps PII billing", func(t *testing.T) {
		res, raw := classifierDown("search", map[string]any{"query": "query"}, nil)
		if sc := failure(t, res, raw, errorCodeInjectionUnavail); sc[piiFilterRequestsField] != float64(1) {
			t.Fatalf("pii_filter_requests = %v, want 1", sc[piiFilterRequestsField])
		}
	})

	t.Run("a fetch the classifier cannot screen fails", func(t *testing.T) {
		res, raw := classifierDown("fetch", map[string]any{"urls": []string{targetURL}}, nil)
		failure(t, res, raw, errorCodeInjectionUnavail)
	})

	t.Run("screening turned off returns results without the classifier", func(t *testing.T) {
		res, raw := classifierDown("fetch", map[string]any{"urls": []string{targetURL}}, map[string]string{headerInjectionCheck: "false"})
		if res.IsError || !strings.Contains(raw, "sensitive-unchecked-text") || !strings.Contains(raw, `"status":"disabled"`) {
			t.Fatalf("expected the page with screening reported disabled, got %s", raw)
		}
	})

	t.Run("a search the PII filter cannot check fails before reaching the provider", func(t *testing.T) {
		failing := &receiptRedactor{err: errors.New("filter down"), result: safeguard.PIIRedactionResult{BillableRequests: &count}}
		provider := &mockSearchProvider{results: searcher.results}
		piiDown := serve(tools.NewService(provider, fetcher, &mockSafeguard{}, failing))
		res, raw := piiDown("search", map[string]any{"query": "alice@example.com"}, nil)
		failure(t, res, raw, errorCodePIIUnavail)
		if provider.lastQuery != "" {
			t.Fatal("an unchecked query reached the search provider")
		}
	})
}

func TestFetchHandler_MaxContentCharsValidationAndTruncation(t *testing.T) {
	const targetURL = "https://example.org/long"
	fetcher := &mockFetcher{results: []fetch.URLResult{{
		URL:     targetURL,
		Status:  fetch.FetchStatusCompleted,
		Content: strings.Repeat("x", 100),
	}}}
	svc := tools.NewService(nil, fetcher, &mockSafeguard{}, nil)
	handler := newFetchHandler(svc, &config.Config{EnableFetchInjectionCheck: true}, nil)

	if _, _, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{URLs: []string{targetURL}, MaxContentChars: -2}); err == nil {
		t.Fatal("expected error for max_content_chars below -1")
	}

	_, unlimited, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{URLs: []string{targetURL}, MaxContentChars: fetch.NoContentLengthLimit})
	if err != nil {
		t.Fatalf("unexpected error for no-limit fetch: %v", err)
	}
	if len(unlimited.Results) != 1 || unlimited.Results[0].Truncated || len(unlimited.Results[0].Content) != 100 {
		t.Fatalf("expected untruncated result for -1, got %+v", unlimited.Results)
	}

	_, result, err := handler(context.Background(), &mcp.CallToolRequest{}, FetchArgs{URLs: []string{targetURL}, MaxContentChars: 20})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Results) != 1 || !result.Results[0].Truncated {
		t.Fatalf("expected truncated result, got %+v", result.Results)
	}
	if !strings.HasPrefix(result.Results[0].Content, strings.Repeat("x", 20)+"\n\n[content truncated]") {
		t.Fatalf("unexpected truncated content: %q", result.Results[0].Content)
	}
	if len(result.Pages) != 1 || !result.Pages[0].Truncated || result.Pages[0].InjectionCheck != safeguard.InjectionStatusPassed {
		t.Fatalf("unexpected page metadata: %+v", result.Pages)
	}
	if result.PromptInjection != (safeguard.PromptInjectionSummary{Status: safeguard.InjectionStatusPassed, Passed: 1}) {
		t.Fatalf("unexpected summary: %+v", result.PromptInjection)
	}
}
