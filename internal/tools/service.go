package tools

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"

	log "github.com/sirupsen/logrus"
	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
)

const (
	// MaxFetchURLs caps how many URLs a single fetch tool call may process.
	MaxFetchURLs = 20

	// MaxSearchResults caps how many results a single search tool call may return.
	MaxSearchResults = 30

	// defaultMaxResults is the search result count applied when the caller
	// does not specify max_results.
	defaultMaxResults = 8

	// defaultMaxContentChars is the per-result snippet/text budget applied
	// when the caller does not specify max_content_chars.
	defaultMaxContentChars = 700

	blockedContentError = "content blocked by safety filters"
)

// ErrInjectionCheckUnavailable is returned when fail-closed prompt-injection
// screening is enabled and the classifier cannot evaluate an item.
var ErrInjectionCheckUnavailable = errors.New("prompt injection check unavailable")

type URLFetcher interface {
	FetchURLs(ctx context.Context, urls []string) []fetch.FetchedPage
}

type DetailedURLFetcher interface {
	FetchURLResults(ctx context.Context, urls []string) []fetch.URLResult
}

type ConfigurableURLFetcher interface {
	FetchURLResultsWithOptions(ctx context.Context, urls []string, opts fetch.Options) []fetch.URLResult
}

type SafeguardChecker interface {
	Check(ctx context.Context, content string) (*safeguard.CheckResult, error)
}

type Options struct {
	MaxResults               int
	MaxContentCharacters     int
	ContentMode              search.ContentMode
	PIICheckEnabled          bool
	PIIAuthorization         string      `json:"-"`
	PIIUsageContext          http.Header `json:"-"`
	InjectionCheckEnabled    bool
	InjectionCheckFailClosed bool
	UserLocationCountry      string
	AllowedDomains           []string
	ExcludedDomains          []string
	Category                 search.Category
	StartPublishedDate       string
	EndPublishedDate         string
}

type SearchOutcome struct {
	PIIFilterRequests *int
	Results           []search.Result
	PIIChecked        bool
	PIIMasked         bool
	RedactedQuery     *string
	PIIRedactions     []safeguard.PIIRedaction
	PromptInjection   safeguard.PromptInjectionSummary
}

type FetchOutcome struct {
	Results         []fetch.URLResult
	PromptInjection safeguard.PromptInjectionSummary
}

type Service struct {
	searcher    search.Provider
	fetcher     URLFetcher
	safeguard   SafeguardChecker
	piiRedactor safeguard.PIIRedactor
}

func NewService(searcher search.Provider, fetcher URLFetcher, safeguardChecker SafeguardChecker, piiRedactor safeguard.PIIRedactor) *Service {
	return &Service{
		searcher:    searcher,
		fetcher:     fetcher,
		safeguard:   safeguardChecker,
		piiRedactor: piiRedactor,
	}
}

func (s *Service) Search(ctx context.Context, query string, opts Options) (SearchOutcome, error) {
	if query == "" {
		return SearchOutcome{}, fmt.Errorf("query is required")
	}

	noFilterRequests := 0
	outcome := SearchOutcome{PIIRedactions: []safeguard.PIIRedaction{}, PIIFilterRequests: &noFilterRequests}
	searchQuery := query
	if opts.PIICheckEnabled && s.piiRedactor != nil {
		redaction, err := s.piiRedactor.Redact(ctx, query, opts.PIIAuthorization, opts.PIIUsageContext)
		outcome.PIIFilterRequests = redaction.BillableRequests
		if err != nil {
			return outcome, fmt.Errorf("PII check failed: %w", err)
		}
		searchQuery = redaction.Text
		outcome.PIIChecked = true
		outcome.PIIMasked = len(redaction.Redactions) > 0
		outcome.RedactedQuery = &searchQuery
		outcome.PIIRedactions = append(outcome.PIIRedactions, redaction.Redactions...)
		if strings.TrimSpace(searchQuery) == "" {
			if opts.InjectionCheckFailClosed && (!opts.InjectionCheckEnabled || s.safeguard == nil) {
				return outcome, ErrInjectionCheckUnavailable
			}
			outcome.Results = []search.Result{}
			outcome.PromptInjection = safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled && s.safeguard != nil, 0, 0, 0)
			return outcome, nil
		}
	}

	if opts.InjectionCheckFailClosed && (!opts.InjectionCheckEnabled || s.safeguard == nil) {
		return outcome, ErrInjectionCheckUnavailable
	}

	maxResults := opts.MaxResults
	if maxResults <= 0 {
		maxResults = defaultMaxResults
	}
	if maxResults > MaxSearchResults {
		maxResults = MaxSearchResults
	}

	maxContentChars := opts.MaxContentCharacters
	if maxContentChars <= 0 {
		maxContentChars = defaultMaxContentChars
	}

	contentMode := opts.ContentMode
	if contentMode == "" {
		contentMode = search.ContentModeHighlights
	}

	results, err := s.searcher.Search(ctx, searchQuery, search.Options{
		MaxResults:           maxResults,
		MaxContentCharacters: maxContentChars,
		ContentMode:          contentMode,
		UserLocationCountry:  opts.UserLocationCountry,
		AllowedDomains:       opts.AllowedDomains,
		ExcludedDomains:      opts.ExcludedDomains,
		Category:             opts.Category,
		StartPublishedDate:   opts.StartPublishedDate,
		EndPublishedDate:     opts.EndPublishedDate,
	})
	if err != nil {
		return outcome, err
	}
	if len(results) > maxResults {
		results = results[:maxResults]
	}

	filtered, summary, err := filterSearchResults(ctx, s.safeguard, opts.InjectionCheckEnabled, opts.InjectionCheckFailClosed, results)
	if err != nil {
		return outcome, err
	}

	outcome.Results = filtered
	outcome.PromptInjection = summary
	return outcome, nil
}

func (s *Service) Fetch(ctx context.Context, urls []string, opts Options) []fetch.FetchedPage {
	if len(urls) == 0 || s.fetcher == nil {
		return nil
	}
	outcome, err := s.FetchDetailed(ctx, urls, opts)
	if err != nil {
		return nil
	}
	return fetch.CompletedPages(outcome.Results)
}

func (s *Service) FetchDetailed(ctx context.Context, urls []string, opts Options) (FetchOutcome, error) {
	if opts.InjectionCheckFailClosed && (!opts.InjectionCheckEnabled || s.safeguard == nil) {
		return FetchOutcome{}, ErrInjectionCheckUnavailable
	}
	if len(urls) == 0 || s.fetcher == nil {
		return FetchOutcome{
			PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled && s.safeguard != nil, 0, 0, 0),
		}, nil
	}
	if len(urls) > MaxFetchURLs {
		urls = urls[:MaxFetchURLs]
	}

	var results []fetch.URLResult
	switch f := s.fetcher.(type) {
	case ConfigurableURLFetcher:
		results = f.FetchURLResultsWithOptions(ctx, urls, fetch.Options{MaxContentChars: opts.MaxContentCharacters})
	case DetailedURLFetcher:
		results = f.FetchURLResults(ctx, urls)
		if opts.MaxContentCharacters > 0 {
			for i := range results {
				if results[i].Status == fetch.FetchStatusCompleted && results[i].Content != "" {
					content, truncated := fetch.TruncateTo(results[i].Content, opts.MaxContentCharacters)
					results[i].Content = content
					results[i].Truncated = results[i].Truncated || truncated
				}
			}
		}
	default:
		pages := s.fetcher.FetchURLs(ctx, urls)
		pagesByURL := make(map[string][]fetch.FetchedPage, len(pages))
		for _, page := range pages {
			pagesByURL[page.URL] = append(pagesByURL[page.URL], page)
		}

		results = make([]fetch.URLResult, 0, len(urls))
		for _, rawURL := range urls {
			queue := pagesByURL[rawURL]
			if len(queue) == 0 {
				results = append(results, fetch.URLResult{
					URL:    rawURL,
					Status: fetch.FetchStatusFailed,
					Error:  "fetch failed",
				})
				continue
			}

			page := queue[0]
			pagesByURL[rawURL] = queue[1:]
			content, truncated := page.Content, page.Truncated
			if opts.MaxContentCharacters > 0 {
				var didTruncate bool
				content, didTruncate = fetch.TruncateTo(content, opts.MaxContentCharacters)
				truncated = truncated || didTruncate
			}
			results = append(results, fetch.URLResult{
				URL:       rawURL,
				Status:    fetch.FetchStatusCompleted,
				Content:   content,
				Truncated: truncated,
			})
		}
	}

	filtered, summary, err := filterFetchResults(ctx, s.safeguard, opts.InjectionCheckEnabled, opts.InjectionCheckFailClosed, results)
	if err != nil {
		return FetchOutcome{}, err
	}

	return FetchOutcome{
		Results:         filtered,
		PromptInjection: summary,
	}, nil
}

type screenOutcome struct {
	statuses []string
	summary  safeguard.PromptInjectionSummary
}

func screenItems(ctx context.Context, checker SafeguardChecker, enabled, failClosed bool, items []string) (screenOutcome, error) {
	if failClosed && (!enabled || checker == nil) {
		return screenOutcome{}, ErrInjectionCheckUnavailable
	}
	if !enabled || checker == nil {
		statuses := make([]string, len(items))
		for i := range statuses {
			statuses[i] = safeguard.InjectionStatusDisabled
		}
		return screenOutcome{
			statuses: statuses,
			summary:  safeguard.SummarizeInjectionChecks(false, 0, 0, 0),
		}, nil
	}
	if len(items) == 0 {
		return screenOutcome{
			summary: safeguard.SummarizeInjectionChecks(true, 0, 0, 0),
		}, nil
	}

	checks := safeguard.CheckItems(ctx, checker, items)
	statuses := make([]string, len(items))
	var passed, blocked, unchecked int
	for i, check := range checks {
		if check.Err != nil {
			if failClosed {
				log.Warn("prompt injection safeguard unavailable; failing closed")
				return screenOutcome{}, ErrInjectionCheckUnavailable
			}
			log.Warn("prompt injection safeguard unavailable; keeping unchecked item")
			statuses[i] = safeguard.InjectionStatusUnchecked
			unchecked++
			continue
		}
		if check.Violation {
			statuses[i] = safeguard.InjectionStatusBlocked
			blocked++
			continue
		}
		statuses[i] = safeguard.InjectionStatusPassed
		passed++
	}
	return screenOutcome{
		statuses: statuses,
		summary:  safeguard.SummarizeInjectionChecks(true, passed, blocked, unchecked),
	}, nil
}

// searchScreeningText is every free-text field a search result returns, so a
// result that passes screening carries no text the classifier did not read.
// The published date is not here because the provider client keeps it only
// when it parses as a date.
func searchScreeningText(result search.Result) string {
	fields := make([]string, 0, 5)
	for _, field := range []string{result.Title, result.URL, result.Author, result.Favicon, result.Content} {
		if field = strings.TrimSpace(field); field != "" {
			fields = append(fields, field)
		}
	}
	return strings.Join(fields, "\n")
}

func filterSearchResults(ctx context.Context, checker SafeguardChecker, enabled, failClosed bool, results []search.Result) ([]search.Result, safeguard.PromptInjectionSummary, error) {
	contents := make([]string, len(results))
	for i, result := range results {
		contents[i] = searchScreeningText(result)
	}

	screened, err := screenItems(ctx, checker, enabled, failClosed, contents)
	if err != nil {
		return nil, safeguard.PromptInjectionSummary{}, err
	}

	filtered := make([]search.Result, 0, len(results))
	for i, result := range results {
		if screened.statuses[i] == safeguard.InjectionStatusBlocked {
			continue
		}
		result.InjectionCheck = screened.statuses[i]
		filtered = append(filtered, result)
	}
	return filtered, screened.summary, nil
}

func filterFetchResults(ctx context.Context, checker SafeguardChecker, enabled, failClosed bool, results []fetch.URLResult) ([]fetch.URLResult, safeguard.PromptInjectionSummary, error) {
	indexes := make([]int, 0, len(results))
	contents := make([]string, 0, len(results))
	filtered := make([]fetch.URLResult, len(results))
	copy(filtered, results)

	for i, result := range results {
		if result.Status != fetch.FetchStatusCompleted || result.Content == "" {
			continue
		}
		indexes = append(indexes, i)
		contents = append(contents, result.Content)
	}

	screened, err := screenItems(ctx, checker, enabled, failClosed, contents)
	if err != nil {
		return nil, safeguard.PromptInjectionSummary{}, err
	}

	for i, status := range screened.statuses {
		resultIndex := indexes[i]
		filtered[resultIndex].InjectionCheck = status
		if status != safeguard.InjectionStatusBlocked {
			continue
		}
		filtered[resultIndex].Status = fetch.FetchStatusFailed
		filtered[resultIndex].Content = ""
		filtered[resultIndex].Truncated = false
		filtered[resultIndex].Error = blockedContentError
	}

	return filtered, screened.summary, nil
}
