package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/tinfoilsh/confidential-websearch/internal/config"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
	"github.com/tinfoilsh/confidential-websearch/internal/usage"
)

// NewMCPServer builds an MCP server exposing the search and fetch tools for a
// single HTTP request. The request is captured so per-request safety headers
// and usage context can be read by the tool handlers.
func NewMCPServer(svc *tools.Service, cfg *config.Config, descriptions config.ToolDescriptions, reporter *usage.Reporter, version string, request *http.Request) *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{
		Name:    "confidential-websearch",
		Version: version,
	}, nil)

	searchSchema, err := permissiveSchema[SearchArgs]()
	if err != nil {
		panic(fmt.Sprintf("building search input schema: %v", err))
	}
	fetchSchema, err := permissiveSchema[FetchArgs]()
	if err != nil {
		panic(fmt.Sprintf("building fetch input schema: %v", err))
	}
	searchOutputSchema, err := jsonschema.For[SearchResult](nil)
	if err != nil {
		panic(fmt.Sprintf("building search output schema: %v", err))
	}
	searchHandler := instrumentTool("search", newSearchHandlerWithUsage(svc, cfg, reporter, request))

	mcp.AddTool(server, &mcp.Tool{
		Name:         "search",
		Description:  descriptions.Search,
		InputSchema:  searchSchema,
		OutputSchema: searchOutputSchema,
	}, func(ctx context.Context, req *mcp.CallToolRequest, args SearchArgs) (*mcp.CallToolResult, any, error) {
		result, output, err := searchHandler(ctx, req, args)
		if result != nil && result.IsError {
			// Nil output preserves the receipt-only error without synthesizing
			// successful-search fields or validating it as a successful result.
			return result, nil, err
		}
		output.IgnoredArguments = ignoredArguments(req.Params.Arguments, searchSchema)
		return result, output, err
	})

	fetchOutputSchema, err := jsonschema.For[FetchResult](nil)
	if err != nil {
		panic(fmt.Sprintf("building fetch output schema: %v", err))
	}
	fetchHandler := instrumentTool("fetch", newFetchHandlerWithUsage(svc, cfg, reporter, request))

	mcp.AddTool(server, &mcp.Tool{
		Name:         "fetch",
		Description:  descriptions.Fetch,
		InputSchema:  fetchSchema,
		OutputSchema: fetchOutputSchema,
	}, func(ctx context.Context, req *mcp.CallToolRequest, args FetchArgs) (*mcp.CallToolResult, any, error) {
		result, output, err := fetchHandler(ctx, req, args)
		if result != nil && result.IsError {
			return result, nil, err
		}
		output.IgnoredArguments = ignoredArguments(req.Params.Arguments, fetchSchema)
		return result, output, err
	})

	enableDownload := false
	if cfg != nil {
		enableDownload = cfg.EnableDownloadTool
	}
	if resolveSafetyFlag(request, HeaderEnableDownload, enableDownload) {
		downloadSchema, err := permissiveSchema[DownloadArgs]()
		if err != nil {
			panic(fmt.Sprintf("building download input schema: %v", err))
		}
		downloadOutputSchema, err := jsonschema.For[DownloadToolResult](nil)
		if err != nil {
			panic(fmt.Sprintf("building download output schema: %v", err))
		}
		downloadHandler := instrumentTool("download", newDownloadHandlerWithUsage(svc, cfg, reporter, request))

		mcp.AddTool(server, &mcp.Tool{
			Name:         "download",
			Description:  descriptions.Download,
			InputSchema:  downloadSchema,
			OutputSchema: downloadOutputSchema,
		}, func(ctx context.Context, req *mcp.CallToolRequest, args DownloadArgs) (*mcp.CallToolResult, any, error) {
			result, output, err := downloadHandler(ctx, req, args)
			if result != nil && result.IsError {
				return result, nil, err
			}
			output.IgnoredArguments = ignoredArguments(req.Params.Arguments, downloadSchema)
			return result, output, err
		})
	}

	return server
}

// permissiveSchema returns the schema inferred from T with
// additionalProperties:false replaced by an open policy. Chat and
// responses model outputs frequently include argument keys that belong
// to other search-tool training distributions (Tavily's recency_days,
// Brave's topn, etc). Dropping the strict additionalProperties check
// lets the handler ignore those keys silently instead of failing the
// tool call with a schema validation error that the model then
// interprets as an instruction to retry. The per-field descriptions
// and required flags from the struct tags are preserved.
func permissiveSchema[T any]() (*jsonschema.Schema, error) {
	schema, err := jsonschema.For[T](nil)
	if err != nil {
		return nil, err
	}
	schema.AdditionalProperties = nil
	return schema, nil
}

// ignoredArguments returns, sorted, the arguments of a tool call that the
// tool's input schema does not name. The schema accepts them (see
// permissiveSchema), so the result lists them to show the caller they had no
// effect.
func ignoredArguments(raw json.RawMessage, schema *jsonschema.Schema) []string {
	var arguments map[string]json.RawMessage
	if json.Unmarshal(raw, &arguments) != nil {
		return nil
	}
	var ignored []string
	for name := range arguments {
		if _, known := schema.Properties[name]; !known {
			ignored = append(ignored, name)
		}
	}
	slices.Sort(ignored)
	return ignored
}

// piiUsageContextKey carries the privacy filter's usage context from the
// usage wrapper to the search handler it wraps.
type piiUsageContextKey struct{}

func newSearchHandlerWithUsage(svc *tools.Service, cfg *config.Config, reporter *usage.Reporter, httpReq *http.Request) mcp.ToolHandlerFor[SearchArgs, SearchResult] {
	inner := newSearchHandler(svc, cfg, httpReq)
	return func(ctx context.Context, req *mcp.CallToolRequest, args SearchArgs) (*mcp.CallToolResult, SearchResult, error) {
		if err := reporter.ReportSession(ctx, httpReq); err != nil {
			return nil, SearchResult{}, err
		}
		piiUsageContext, err := reporter.ChildUsageContext(httpReq)
		if err != nil {
			return nil, SearchResult{}, err
		}
		return inner(context.WithValue(ctx, piiUsageContextKey{}, piiUsageContext), req, args)
	}
}

func newFetchHandlerWithUsage(svc *tools.Service, cfg *config.Config, reporter *usage.Reporter, httpReq *http.Request) mcp.ToolHandlerFor[FetchArgs, FetchResult] {
	inner := newFetchHandler(svc, cfg, httpReq)
	return func(ctx context.Context, req *mcp.CallToolRequest, args FetchArgs) (*mcp.CallToolResult, FetchResult, error) {
		if err := reporter.ReportSession(ctx, httpReq); err != nil {
			return nil, FetchResult{}, err
		}
		return inner(ctx, req, args)
	}
}

func newDownloadHandlerWithUsage(svc *tools.Service, cfg *config.Config, reporter *usage.Reporter, httpReq *http.Request) mcp.ToolHandlerFor[DownloadArgs, DownloadToolResult] {
	inner := newDownloadHandler(svc, cfg, httpReq)
	return func(ctx context.Context, req *mcp.CallToolRequest, args DownloadArgs) (*mcp.CallToolResult, DownloadToolResult, error) {
		if err := reporter.ReportSession(ctx, httpReq); err != nil {
			return nil, DownloadToolResult{}, err
		}
		return inner(ctx, req, args)
	}
}
