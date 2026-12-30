package tools

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"mime"
	"net/http"
	"strings"
	"unicode/utf8"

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
	defaultMaxContentChars = search.DefaultMaxContentCharacters

	blockedContentError            = "content blocked by safety filters"
	downloadUnavailableError       = "download unavailable"
	downloadFailedError            = "download failed"
	invalidDownloadPayloadError    = "invalid download payload"
	synthesizedDownloadContentType = "text/markdown; charset=utf-8"
)

// ErrInjectionCheckUnavailable is returned when prompt-injection screening is
// on and the classifier cannot evaluate an item, so nothing unscreened is
// returned.
var ErrInjectionCheckUnavailable = errors.New("prompt injection check unavailable")

// ErrPIICheckUnavailable is returned when the PII check is on and cannot run,
// so the query is never sent unchecked.
var ErrPIICheckUnavailable = errors.New("PII check unavailable")

type URLFetcher interface {
	FetchURLs(ctx context.Context, urls []string) []fetch.FetchedPage
}

type DetailedURLFetcher interface {
	FetchURLResults(ctx context.Context, urls []string) []fetch.URLResult
}

type ConfigurableURLFetcher interface {
	FetchURLResultsWithOptions(ctx context.Context, urls []string, opts fetch.Options) []fetch.URLResult
}

type URLDownloader interface {
	DownloadURL(ctx context.Context, rawURL string, opts fetch.DownloadOptions) fetch.DownloadResult
}

type SafeguardChecker interface {
	Check(ctx context.Context, content string) (*safeguard.CheckResult, error)
}

type Options struct {
	MaxResults            int
	MaxContentCharacters  int
	ContentMode           search.ContentMode
	PIICheckEnabled       bool
	PIIAuthorization      string      `json:"-"`
	PIIUsageContext       http.Header `json:"-"`
	InjectionCheckEnabled bool
	UserLocationCountry   string
	AllowedDomains        []string
	ExcludedDomains       []string
	Category              search.Category
	StartPublishedDate    string
	EndPublishedDate      string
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

type DownloadOutcome struct {
	Result          fetch.DownloadResult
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
	if opts.InjectionCheckEnabled && s.safeguard == nil {
		return outcome, ErrInjectionCheckUnavailable
	}
	searchQuery := query
	if opts.PIICheckEnabled {
		if s.piiRedactor == nil {
			return outcome, ErrPIICheckUnavailable
		}
		redaction, err := s.piiRedactor.Redact(ctx, query, opts.PIIAuthorization, opts.PIIUsageContext)
		outcome.PIIFilterRequests = redaction.BillableRequests
		if err != nil {
			return outcome, fmt.Errorf("%w: %w", ErrPIICheckUnavailable, err)
		}
		searchQuery = redaction.Text
		outcome.PIIChecked = true
		outcome.PIIMasked = len(redaction.Redactions) > 0
		outcome.RedactedQuery = &searchQuery
		outcome.PIIRedactions = append(outcome.PIIRedactions, redaction.Redactions...)
		if strings.TrimSpace(searchQuery) == "" {
			outcome.Results = []search.Result{}
			outcome.PromptInjection = safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 0, 0)
			return outcome, nil
		}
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

	filtered, summary, err := filterSearchResults(ctx, s.safeguard, opts.InjectionCheckEnabled, results)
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
	if opts.InjectionCheckEnabled && s.safeguard == nil {
		return FetchOutcome{}, ErrInjectionCheckUnavailable
	}
	if len(urls) == 0 || s.fetcher == nil {
		return FetchOutcome{
			PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 0, 0),
		}, nil
	}
	if len(urls) > MaxFetchURLs {
		urls = urls[:MaxFetchURLs]
	}

	results := s.fetchRawResults(ctx, urls, opts.MaxContentCharacters)

	filtered, summary, err := filterFetchResults(ctx, s.safeguard, opts.InjectionCheckEnabled, results)
	if err != nil {
		return FetchOutcome{}, err
	}

	return FetchOutcome{
		Results:         filtered,
		PromptInjection: summary,
	}, nil
}

func (s *Service) fetchRawResults(ctx context.Context, urls []string, maxContentCharacters int) []fetch.URLResult {
	var results []fetch.URLResult
	switch f := s.fetcher.(type) {
	case ConfigurableURLFetcher:
		results = f.FetchURLResultsWithOptions(ctx, urls, fetch.Options{MaxContentChars: maxContentCharacters})
	case DetailedURLFetcher:
		fetched := f.FetchURLResults(ctx, urls)
		results = make([]fetch.URLResult, len(fetched))
		copy(results, fetched)
		if maxContentCharacters > 0 {
			for i := range results {
				if results[i].Status == fetch.FetchStatusCompleted && results[i].Content != "" {
					content, truncated := fetch.TruncateTo(results[i].Content, maxContentCharacters)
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
			if maxContentCharacters > 0 {
				var didTruncate bool
				content, didTruncate = fetch.TruncateTo(content, maxContentCharacters)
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
	return results
}

func (s *Service) Download(ctx context.Context, rawURL string, opts Options, maxBytes int) (DownloadOutcome, error) {
	if strings.TrimSpace(rawURL) == "" {
		return DownloadOutcome{}, fmt.Errorf("url is required")
	}
	if opts.InjectionCheckEnabled && s.safeguard == nil {
		return DownloadOutcome{}, ErrInjectionCheckUnavailable
	}

	effectiveMaxBytes := maxBytes
	if effectiveMaxBytes <= 0 {
		effectiveMaxBytes = fetch.DefaultMaxDownloadBytes
	}
	if effectiveMaxBytes > fetch.MaxDownloadBytes {
		effectiveMaxBytes = fetch.MaxDownloadBytes
	}

	if s.fetcher == nil {
		return DownloadOutcome{
			Result: fetch.DownloadResult{
				URL:    rawURL,
				Status: fetch.FetchStatusFailed,
				Error:  downloadUnavailableError,
			},
			PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 0, 0),
		}, nil
	}

	var result fetch.DownloadResult
	if downloader, ok := s.fetcher.(URLDownloader); ok {
		result = downloader.DownloadURL(ctx, rawURL, fetch.DownloadOptions{MaxBytes: effectiveMaxBytes})
	} else {
		result = s.synthesizeDownload(ctx, rawURL, effectiveMaxBytes)
	}

	if result.Status != fetch.FetchStatusCompleted {
		return DownloadOutcome{
			Result:          result,
			PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 0, 0),
		}, nil
	}

	raw, err := base64.StdEncoding.DecodeString(result.Base64)
	if err != nil || len(raw) == 0 {
		return DownloadOutcome{
			Result: fetch.DownloadResult{
				URL:    result.URL,
				Status: fetch.FetchStatusFailed,
				Error:  invalidDownloadPayloadError,
			},
			PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 0, 0),
		}, nil
	}

	result.InjectionCheck = safeguard.InjectionStatusDisabled
	if opts.InjectionCheckEnabled {
		text, scope, err := downloadScreeningText(result, raw)
		if err != nil {
			return DownloadOutcome{}, err
		}
		blocked, err := safeguard.CheckDownload(ctx, s.safeguard, text)
		if err != nil {
			log.Warn("prompt injection safeguard unavailable; failing closed")
			return DownloadOutcome{}, ErrInjectionCheckUnavailable
		}
		if blocked {
			return DownloadOutcome{
				Result: fetch.DownloadResult{
					URL:            result.URL,
					Status:         fetch.FetchStatusFailed,
					Error:          blockedContentError,
					InjectionCheck: safeguard.InjectionStatusBlocked,
				},
				PromptInjection: safeguard.SummarizeInjectionChecks(true, 0, 1),
			}, nil
		}
		result.InjectionCheck = scope
	}

	preview, truncated := fetch.TruncateTo(result.Markdown, fetch.DefaultMaxContentLength)
	result.Markdown, result.Truncated = preview, result.Truncated || truncated
	return DownloadOutcome{
		Result:          result,
		PromptInjection: safeguard.SummarizeInjectionChecks(opts.InjectionCheckEnabled, 1, 0),
	}, nil
}

func (s *Service) synthesizeDownload(ctx context.Context, rawURL string, maxBytes int) fetch.DownloadResult {
	fetched := s.fetchRawResults(ctx, []string{rawURL}, fetch.NoContentLengthLimit)
	if len(fetched) == 0 || fetched[0].Status != fetch.FetchStatusCompleted {
		errMsg := downloadFailedError
		if len(fetched) > 0 && fetched[0].Error != "" {
			errMsg = fetched[0].Error
		}
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  errMsg,
		}
	}
	if fetched[0].Truncated {
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  fetch.DownloadTooLargeError,
		}
	}

	raw := []byte(fetched[0].Content)
	if len(raw) == 0 {
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  fetch.EmptyContentError,
		}
	}
	if len(raw) > maxBytes {
		return fetch.DownloadResult{
			URL:    rawURL,
			Status: fetch.FetchStatusFailed,
			Error:  fetch.DownloadTooLargeError,
		}
	}

	sum := sha256.Sum256(raw)
	return fetch.DownloadResult{
		URL:         rawURL,
		FinalURL:    fetched[0].URL,
		Status:      fetch.FetchStatusCompleted,
		ContentType: synthesizedDownloadContentType,
		SizeBytes:   len(raw),
		SHA256:      hex.EncodeToString(sum[:]),
		Base64:      base64.StdEncoding.EncodeToString(raw),
		Markdown:    fetched[0].Content,
	}
}

func isTextDownload(contentType string, raw []byte) bool {
	const (
		genericType = "application/octet-stream"
		jsonType    = "application/json"
		xmlType     = "application/xml"
		csvType     = "application/csv"
		textPrefix  = "text/"
		jsonSuffix  = "+json"
		xmlSuffix   = "+xml"
	)
	mediaType, _, _ := mime.ParseMediaType(contentType)
	if mediaType == "" || mediaType == genericType {
		mediaType = http.DetectContentType(raw)
	}
	return strings.HasPrefix(mediaType, textPrefix) || mediaType == jsonType ||
		mediaType == xmlType || mediaType == csvType ||
		strings.HasSuffix(mediaType, jsonSuffix) || strings.HasSuffix(mediaType, xmlSuffix)
}

func downloadScreeningText(result fetch.DownloadResult, raw []byte) (string, string, error) {
	textFile := isTextDownload(result.ContentType, raw)
	readable := utf8.Valid(raw) && bytes.IndexByte(raw, 0) < 0
	if result.Truncated || (textFile && !readable) || (!textFile && strings.TrimSpace(result.Markdown) == "") {
		return "", "", ErrInjectionCheckUnavailable
	}

	fields := []string{result.URL}
	if result.FinalURL != result.URL {
		fields = append(fields, result.FinalURL)
	}
	fields = append(fields, result.ContentType, result.Markdown)
	// Examine readable bytes even if the origin mislabeled them. A binary
	// format can have an ASCII representation and still require extraction.
	if readable && string(raw) != result.Markdown {
		fields = append(fields, string(raw))
	}
	scope := safeguard.InjectionStatusPassed
	if !textFile {
		scope = safeguard.InjectionStatusExtractedTextOnly
	}
	return strings.Join(fields, "\n"), scope, nil
}

type screenOutcome struct {
	statuses []string
	summary  safeguard.PromptInjectionSummary
}

func screenItems(ctx context.Context, checker SafeguardChecker, enabled bool, items []string) (screenOutcome, error) {
	if !enabled {
		statuses := make([]string, len(items))
		for i := range statuses {
			statuses[i] = safeguard.InjectionStatusDisabled
		}
		return screenOutcome{
			statuses: statuses,
			summary:  safeguard.SummarizeInjectionChecks(false, 0, 0),
		}, nil
	}
	if checker == nil {
		return screenOutcome{}, ErrInjectionCheckUnavailable
	}
	if len(items) == 0 {
		return screenOutcome{
			summary: safeguard.SummarizeInjectionChecks(true, 0, 0),
		}, nil
	}

	checks := safeguard.CheckItems(ctx, checker, items)
	statuses := make([]string, len(items))
	var passed, blocked int
	for i, check := range checks {
		if check.Err != nil {
			log.Warn("prompt injection safeguard unavailable; failing closed")
			return screenOutcome{}, ErrInjectionCheckUnavailable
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
		summary:  safeguard.SummarizeInjectionChecks(true, passed, blocked),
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

func filterSearchResults(ctx context.Context, checker SafeguardChecker, enabled bool, results []search.Result) ([]search.Result, safeguard.PromptInjectionSummary, error) {
	contents := make([]string, len(results))
	for i, result := range results {
		contents[i] = searchScreeningText(result)
	}

	screened, err := screenItems(ctx, checker, enabled, contents)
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

func filterFetchResults(ctx context.Context, checker SafeguardChecker, enabled bool, results []fetch.URLResult) ([]fetch.URLResult, safeguard.PromptInjectionSummary, error) {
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

	screened, err := screenItems(ctx, checker, enabled, contents)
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
