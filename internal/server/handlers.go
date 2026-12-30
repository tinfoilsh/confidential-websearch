package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/tinfoilsh/confidential-websearch/internal/config"
	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
)

// Per-request safety override headers set by the model-router when the caller
// sends `pii_check_options` or `prompt_injection_check_options` on the
// originating OpenAI request. When the header is absent the server falls back
// to its env-driven defaults, so self-hosted deployments keep working without
// the router in front of them.
const (
	headerPIICheck            = "X-Tinfoil-Tool-PII-Check"
	headerInjectionCheck      = "X-Tinfoil-Tool-Injection-Check"
	HeaderEnableDownload      = "X-Tinfoil-Tool-Download"
	searchProviderError       = "search provider unavailable; retry after a short delay"
	injectionUnavailableError = "prompt injection check unavailable"
	piiUnavailableError       = "PII check unavailable"
	errorCodeField            = "error_code"
	errorCodeInjectionUnavail = "injection_check_unavailable"
	errorCodePIIUnavail       = "pii_check_unavailable"
	piiFilterRequestsField    = "pii_filter_requests"
)

// resolveSafetyFlag picks between a per-request header override and the
// server-level default. An empty header means the caller (router) said nothing
// and the env-backed config value wins; any other value is parsed as a bool
// with the same semantics as `strconv.ParseBool`. Unparseable header values
// fall back to the default so a malformed header can never silently weaken
// filtering compared to what the operator configured.
func resolveSafetyFlag(req *http.Request, header string, fallback bool) bool {
	if req == nil {
		return fallback
	}
	value := strings.TrimSpace(req.Header.Get(header))
	if value == "" {
		return fallback
	}
	switch strings.ToLower(value) {
	case "true", "1":
		return true
	case "false", "0":
		return false
	default:
		return fallback
	}
}

type SearchArgs struct {
	Query               string   `json:"query" jsonschema:"Natural language search query. Be specific and descriptive for better results. Max ~400 characters."`
	MaxResults          int      `json:"max_results,omitempty" jsonschema:"Number of results to return (1-30). Defaults to 8 if omitted or set to 0. Use fewer for focused queries and more for broad research."`
	UserLocationCountry string   `json:"user_location_country,omitempty" jsonschema:"ISO 3166-1 alpha-2 country code to bias results toward (e.g. 'US', 'GB', 'DE'). Maps to OpenAI web_search_options.user_location.approximate.country."`
	AllowedDomains      []string `json:"allowed_domains,omitempty" jsonschema:"If set, only return results from these domains. Maps to OpenAI filters.allowed_domains."`
	ExcludedDomains     []string `json:"excluded_domains,omitempty" jsonschema:"If set, drop results from these domains. Useful for filtering out aggregators, SEO farms, or known-low-quality sources."`
	ContentMode         string   `json:"content_mode,omitempty" jsonschema:"Per-result content granularity: 'highlights' (default) returns key excerpts relevant to the query; 'text' returns the full page text as markdown."`
	MaxContentChars     int      `json:"max_content_chars,omitempty" jsonschema:"Per-result character budget for the snippet/text returned in each hit. Defaults to 1500. Higher values return more context at the cost of more tokens."`
	Category            string   `json:"category,omitempty" jsonschema:"Restrict results to one of: 'company', 'people', 'research paper', 'news', 'personal site', 'financial report'. Note: 'company' and 'people' disable date filters and excluded_domains."`
	StartPublishedDate  string   `json:"start_published_date,omitempty" jsonschema:"Only include results published at or after this ISO-8601 date (e.g. '2024-01-01' or '2024-01-01T00:00:00Z')."`
	EndPublishedDate    string   `json:"end_published_date,omitempty" jsonschema:"Only include results published at or before this ISO-8601 date."`
}

type SearchResult struct {
	PIIFilterRequests *int                             `json:"pii_filter_requests" jsonschema:"Billable privacy filter requests reported by the endpoint. Null means billing is unknown. Independent of whether PII was detected or search succeeded."`
	Results           []search.Result                  `json:"results"`
	PIIChecked        bool                             `json:"pii_checked" jsonschema:"Whether the PII check completed for this query."`
	PIIMasked         bool                             `json:"pii_masked" jsonschema:"Whether sensitive spans were removed. This does not mean the search was blocked."`
	RedactedQuery     *string                          `json:"redacted_query,omitempty" jsonschema:"Query after PII filtering. Present only when pii_checked is true. An empty or whitespace-only query is not sent to the search provider."`
	PIIRedactions     []safeguard.PIIRedaction         `json:"pii_redactions" jsonschema:"Removed spans by category and zero-based Unicode code point offsets in the original query, with exclusive end offsets. Does not include removed text."`
	PromptInjection   safeguard.PromptInjectionSummary `json:"prompt_injection" jsonschema:"Summary of prompt-injection screening for this search."`
	IgnoredArguments  []string                         `json:"ignored_arguments,omitempty" jsonschema:"Arguments of this call that the search tool does not accept, sorted. They had no effect. Absent when every argument was used."`
}

type FetchArgs struct {
	URLs            []string `json:"urls" jsonschema:"One or more HTTP/HTTPS URLs to fetch. Each page is rendered in a headless browser and converted to clean markdown. Maximum 20 URLs per request."`
	AllowedDomains  []string `json:"allowed_domains,omitempty" jsonschema:"If set, reject any URL whose host is not in the list. Maps to OpenAI filters.allowed_domains."`
	ExcludedDomains []string `json:"excluded_domains,omitempty" jsonschema:"If set, reject any URL whose host is in the list or is a subdomain of a listed domain."`
	MaxContentChars int      `json:"max_content_chars,omitempty" jsonschema:"Maximum Unicode code points returned per fetched page. Omit or set to 0 for the default (50000); set to -1 for no truncation limit."`
}

type FetchResult struct {
	Pages            []fetch.FetchedPage              `json:"pages,omitempty"`
	Results          []fetch.URLResult                `json:"results"`
	PromptInjection  safeguard.PromptInjectionSummary `json:"prompt_injection" jsonschema:"Summary of prompt-injection screening for fetched pages."`
	IgnoredArguments []string                         `json:"ignored_arguments,omitempty" jsonschema:"Arguments of this call that the fetch tool does not accept, sorted. They had no effect. Absent when every argument was used."`
}

type DownloadArgs struct {
	URL             string   `json:"url" jsonschema:"HTTP or HTTPS URL of the file or page to download with zero data retention."`
	AllowedDomains  []string `json:"allowed_domains,omitempty" jsonschema:"If set, reject the URL when its host is not in the list or a subdomain of a listed domain."`
	ExcludedDomains []string `json:"excluded_domains,omitempty" jsonschema:"If set, reject the URL when its host is in the list or is a subdomain of a listed domain."`
	MaxBytes        int      `json:"max_bytes,omitempty" jsonschema:"Maximum decoded file size in bytes (1-16777216). Omit or set to 0 for the default (16777216)."`
}

type DownloadToolResult struct {
	Result           fetch.DownloadResult             `json:"result"`
	PromptInjection  safeguard.PromptInjectionSummary `json:"prompt_injection" jsonschema:"Summary of prompt-injection screening for the downloaded text. See result.injection_check for coverage."`
	IgnoredArguments []string                         `json:"ignored_arguments,omitempty" jsonschema:"Arguments of this call that the download tool does not accept, sorted. They had no effect. Absent when every argument was used."`
}

func newSearchHandler(svc *tools.Service, cfg *config.Config, httpReq *http.Request) mcp.ToolHandlerFor[SearchArgs, SearchResult] {
	return func(ctx context.Context, req *mcp.CallToolRequest, args SearchArgs) (*mcp.CallToolResult, SearchResult, error) {
		if args.Query == "" {
			return nil, SearchResult{}, fmt.Errorf("the 'query' parameter is required: provide a non-empty search query string describing what you want to find")
		}
		if args.MaxResults < 0 {
			return nil, SearchResult{}, fmt.Errorf("'max_results' must be non-negative; use 0 to apply the default")
		}
		if args.MaxResults > tools.MaxSearchResults {
			return nil, SearchResult{}, fmt.Errorf("'max_results' must not exceed %d", tools.MaxSearchResults)
		}

		contentMode, err := parseContentMode(args.ContentMode)
		if err != nil {
			return nil, SearchResult{}, err
		}

		category, err := parseCategory(args.Category)
		if err != nil {
			return nil, SearchResult{}, err
		}

		startPublishedDate, err := normalizeDate("start_published_date", args.StartPublishedDate)
		if err != nil {
			return nil, SearchResult{}, err
		}
		endPublishedDate, err := normalizeDate("end_published_date", args.EndPublishedDate)
		if err != nil {
			return nil, SearchResult{}, err
		}

		excludedDomains := normalizeDomains(args.ExcludedDomains)

		if err := validateCategoryCompatibility(category, startPublishedDate, endPublishedDate, excludedDomains); err != nil {
			return nil, SearchResult{}, err
		}

		authorization := ""
		if httpReq != nil {
			authorization = httpReq.Header.Get("Authorization")
		}
		piiUsageContext, _ := ctx.Value(piiUsageContextKey{}).(http.Header)
		outcome, err := svc.Search(ctx, args.Query, tools.Options{
			MaxResults:            args.MaxResults,
			MaxContentCharacters:  args.MaxContentChars,
			ContentMode:           contentMode,
			PIICheckEnabled:       resolveSafetyFlag(httpReq, headerPIICheck, cfg.EnablePIICheck),
			PIIAuthorization:      authorization,
			PIIUsageContext:       piiUsageContext,
			InjectionCheckEnabled: resolveSafetyFlag(httpReq, headerInjectionCheck, cfg.EnableSearchInjectionCheck),
			UserLocationCountry:   strings.ToUpper(strings.TrimSpace(args.UserLocationCountry)),
			AllowedDomains:        normalizeDomains(args.AllowedDomains),
			ExcludedDomains:       excludedDomains,
			Category:              category,
			StartPublishedDate:    startPublishedDate,
			EndPublishedDate:      endPublishedDate,
		})
		if err != nil {
			if errors.Is(err, tools.ErrInjectionCheckUnavailable) {
				return &mcp.CallToolResult{
					IsError: true,
					Content: []mcp.Content{&mcp.TextContent{Text: injectionUnavailableError}},
					StructuredContent: map[string]any{
						errorCodeField:         errorCodeInjectionUnavail,
						piiFilterRequestsField: outcome.PIIFilterRequests,
					},
				}, SearchResult{}, nil
			}
			if errors.Is(err, tools.ErrPIICheckUnavailable) {
				return &mcp.CallToolResult{
					IsError: true,
					Content: []mcp.Content{&mcp.TextContent{Text: piiUnavailableError}},
					StructuredContent: map[string]any{
						errorCodeField:         errorCodePIIUnavail,
						piiFilterRequestsField: outcome.PIIFilterRequests,
					},
				}, SearchResult{}, nil
			}
			return &mcp.CallToolResult{
				IsError:           true,
				Content:           []mcp.Content{&mcp.TextContent{Text: searchProviderError}},
				StructuredContent: map[string]any{piiFilterRequestsField: outcome.PIIFilterRequests},
			}, SearchResult{}, nil
		}
		return nil, SearchResult{
			PIIFilterRequests: outcome.PIIFilterRequests,
			Results:           outcome.Results,
			PIIChecked:        outcome.PIIChecked,
			PIIMasked:         outcome.PIIMasked,
			RedactedQuery:     outcome.RedactedQuery,
			PIIRedactions:     outcome.PIIRedactions,
			PromptInjection:   outcome.PromptInjection,
		}, nil
	}
}

func newFetchHandler(svc *tools.Service, cfg *config.Config, httpReq *http.Request) mcp.ToolHandlerFor[FetchArgs, FetchResult] {
	return func(ctx context.Context, req *mcp.CallToolRequest, args FetchArgs) (*mcp.CallToolResult, FetchResult, error) {
		if len(args.URLs) == 0 {
			return nil, FetchResult{}, fmt.Errorf("the 'urls' parameter is required: provide at least one valid HTTP or HTTPS URL to fetch")
		}
		if len(args.URLs) > tools.MaxFetchURLs {
			return nil, FetchResult{}, fmt.Errorf("'urls' must contain at most %d entries", tools.MaxFetchURLs)
		}
		if args.MaxContentChars < fetch.NoContentLengthLimit {
			return nil, FetchResult{}, fmt.Errorf("'max_content_chars' must be positive, 0 for default, or %d for no limit", fetch.NoContentLengthLimit)
		}

		injectionEnabled := resolveSafetyFlag(httpReq, headerInjectionCheck, cfg.EnableFetchInjectionCheck)
		urls, rejected := splitAllowedURLs(args.URLs, normalizeDomains(args.AllowedDomains), normalizeDomains(args.ExcludedDomains))
		if len(urls) == 0 {
			return nil, FetchResult{
				Results:         rejected,
				PromptInjection: safeguard.SummarizeInjectionChecks(injectionEnabled, 0, 0),
			}, nil
		}

		outcome, err := svc.FetchDetailed(ctx, urls, tools.Options{
			MaxContentCharacters:  args.MaxContentChars,
			PIICheckEnabled:       false,
			InjectionCheckEnabled: injectionEnabled,
		})
		if err != nil {
			if errors.Is(err, tools.ErrInjectionCheckUnavailable) {
				return &mcp.CallToolResult{
					IsError:           true,
					Content:           []mcp.Content{&mcp.TextContent{Text: injectionUnavailableError}},
					StructuredContent: map[string]any{errorCodeField: errorCodeInjectionUnavail},
				}, FetchResult{}, nil
			}
			return nil, FetchResult{}, err
		}
		results := append(outcome.Results, rejected...)

		return nil, FetchResult{
			Pages:           fetch.CompletedPages(results),
			Results:         results,
			PromptInjection: outcome.PromptInjection,
		}, nil
	}
}

func newDownloadHandler(svc *tools.Service, cfg *config.Config, httpReq *http.Request) mcp.ToolHandlerFor[DownloadArgs, DownloadToolResult] {
	return func(ctx context.Context, req *mcp.CallToolRequest, args DownloadArgs) (*mcp.CallToolResult, DownloadToolResult, error) {
		if strings.TrimSpace(args.URL) == "" {
			return nil, DownloadToolResult{}, fmt.Errorf("the 'url' parameter is required: provide a valid HTTP or HTTPS URL to download")
		}
		if err := validateDownloadURL(args.URL); err != nil {
			return nil, DownloadToolResult{}, err
		}
		if args.MaxBytes < 0 {
			return nil, DownloadToolResult{}, fmt.Errorf("'max_bytes' must be non-negative; use 0 to apply the default")
		}
		if args.MaxBytes > fetch.MaxDownloadBytes {
			return nil, DownloadToolResult{}, fmt.Errorf("'max_bytes' must not exceed %d", fetch.MaxDownloadBytes)
		}

		injectionEnabled := resolveSafetyFlag(httpReq, headerInjectionCheck, cfg.EnableFetchInjectionCheck)
		allowed, rejected := splitAllowedURLs([]string{args.URL}, normalizeDomains(args.AllowedDomains), normalizeDomains(args.ExcludedDomains))
		if len(allowed) == 0 {
			return nil, DownloadToolResult{
				Result: fetch.DownloadResult{
					URL:    args.URL,
					Status: fetch.FetchStatusFailed,
					Error:  rejected[0].Error,
				},
				PromptInjection: safeguard.SummarizeInjectionChecks(injectionEnabled, 0, 0),
			}, nil
		}

		outcome, err := svc.Download(ctx, allowed[0], tools.Options{
			PIICheckEnabled:       false,
			InjectionCheckEnabled: injectionEnabled,
		}, args.MaxBytes)
		if err != nil {
			if errors.Is(err, tools.ErrInjectionCheckUnavailable) {
				return &mcp.CallToolResult{
					IsError:           true,
					Content:           []mcp.Content{&mcp.TextContent{Text: injectionUnavailableError}},
					StructuredContent: map[string]any{errorCodeField: errorCodeInjectionUnavail},
				}, DownloadToolResult{}, nil
			}
			return nil, DownloadToolResult{}, err
		}

		return nil, DownloadToolResult{
			Result:          outcome.Result,
			PromptInjection: outcome.PromptInjection,
		}, nil
	}
}

func validateDownloadURL(raw string) error {
	parsed, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || parsed.Hostname() == "" || parsed.User != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return fmt.Errorf("invalid 'url' %q: expected a valid HTTP or HTTPS URL without credentials", raw)
	}
	return nil
}

// parseContentMode normalizes the optional content_mode argument into the
// search package's enum. An empty string means "use the service default"
// (highlights) so existing callers keep their current behavior.
func parseContentMode(raw string) (search.ContentMode, error) {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	switch trimmed {
	case "":
		return "", nil
	case string(search.ContentModeText):
		return search.ContentModeText, nil
	case string(search.ContentModeHighlights):
		return search.ContentModeHighlights, nil
	default:
		return "", fmt.Errorf("invalid content_mode %q: expected 'text' or 'highlights'", raw)
	}
}

// parseCategory validates the category argument against Exa's enum. Empty
// means no category filter.
func parseCategory(raw string) (search.Category, error) {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "" {
		return "", nil
	}
	switch search.Category(trimmed) {
	case search.CategoryCompany,
		search.CategoryPeople,
		search.CategoryResearchPaper,
		search.CategoryNews,
		search.CategoryPersonalSite,
		search.CategoryFinancialReport:
		return search.Category(trimmed), nil
	default:
		return "", fmt.Errorf("invalid category %q: expected one of 'company', 'people', 'research paper', 'news', 'personal site', 'financial report'", raw)
	}
}

// normalizeDate validates an ISO-8601 date/datetime. Accepts both the date-only
// (YYYY-MM-DD) and full RFC 3339 shapes Exa documents. Returns the canonical
// RFC 3339 form with a UTC midnight when only a date was supplied.
func normalizeDate(field, raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", nil
	}
	if t, err := time.Parse(time.RFC3339, trimmed); err == nil {
		return t.UTC().Format(time.RFC3339), nil
	}
	if t, err := time.Parse("2006-01-02", trimmed); err == nil {
		return t.UTC().Format(time.RFC3339), nil
	}
	return "", fmt.Errorf("invalid %s %q: expected ISO-8601 date (YYYY-MM-DD) or RFC 3339 datetime", field, raw)
}

// validateCategoryCompatibility rejects filter combinations that Exa will 400
// on, so callers get a clear error rather than an opaque provider failure.
func validateCategoryCompatibility(category search.Category, startPublished, endPublished string, excludedDomains []string) error {
	if category != search.CategoryCompany && category != search.CategoryPeople {
		return nil
	}
	if startPublished != "" || endPublished != "" {
		return fmt.Errorf("category %q does not support date filters: remove start_published_date / end_published_date", category)
	}
	if len(excludedDomains) > 0 {
		return fmt.Errorf("category %q does not support excluded_domains: remove excluded_domains", category)
	}
	return nil
}

// normalizeDomains trims whitespace, lowercases each entry, and removes the
// trailing dot of a fully qualified name, dropping empties and duplicates so
// downstream matching is case-insensitive and stable.
func normalizeDomains(domains []string) []string {
	if len(domains) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(domains))
	out := make([]string, 0, len(domains))
	for _, domain := range domains {
		trimmed := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(domain)), ".")
		if trimmed == "" {
			continue
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}

// splitAllowedURLs partitions the requested URLs into ones whose host is
// allowed by the domain filters and pre-built failure records for the rest.
// When both filters are empty, every URL is considered allowed.
func splitAllowedURLs(urls, allowedDomains, excludedDomains []string) ([]string, []fetch.URLResult) {
	if len(allowedDomains) == 0 && len(excludedDomains) == 0 {
		return urls, nil
	}
	allowed := make([]string, 0, len(urls))
	rejected := make([]fetch.URLResult, 0)
	for _, raw := range urls {
		reason := ""
		if len(allowedDomains) > 0 && !hostAllowed(raw, allowedDomains) {
			reason = fmt.Sprintf("host is not in allowed_domains filter (%s)", strings.Join(allowedDomains, ", "))
		} else if len(excludedDomains) > 0 {
			reason = excludedDomainsRejection(raw, excludedDomains)
		}
		if reason == "" {
			allowed = append(allowed, raw)
			continue
		}
		rejected = append(rejected, fetch.URLResult{
			URL:    raw,
			Status: fetch.FetchStatusFailed,
			Error:  reason,
		})
	}
	return allowed, rejected
}

// hostAllowed reports whether rawURL's host is in the allowed-domain list.
// A domain entry matches either the exact host or any subdomain of it, mirroring
// the behavior documented by OpenAI for filters.allowed_domains.
func hostAllowed(rawURL string, allowedDomains []string) bool {
	parsed, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil {
		return false
	}
	host := strings.TrimSuffix(strings.ToLower(parsed.Hostname()), ".")
	if host == "" {
		return false
	}
	return hostInDomains(host, allowedDomains)
}

// excludedDomainsRejection returns why rawURL fails the excluded-domain
// filter, or an empty string when it passes. Entries match the same way as in
// hostAllowed. A URL with no readable host is refused because the fetch
// provider could still resolve it to an excluded site.
func excludedDomainsRejection(rawURL string, excludedDomains []string) string {
	host := ""
	if parsed, err := url.Parse(strings.TrimSpace(rawURL)); err == nil {
		// A trailing dot is the fully qualified spelling of the same host.
		host = strings.TrimSuffix(strings.ToLower(parsed.Hostname()), ".")
	}
	if host == "" {
		return "URL has no readable host to check against excluded_domains filter"
	}
	if hostInDomains(host, excludedDomains) {
		return fmt.Sprintf("host is in excluded_domains filter (%s)", strings.Join(excludedDomains, ", "))
	}
	return ""
}

// hostInDomains reports whether host equals one of domains or is a subdomain
// of one.
func hostInDomains(host string, domains []string) bool {
	for _, domain := range domains {
		if host == domain || strings.HasSuffix(host, "."+domain) {
			return true
		}
	}
	return false
}
