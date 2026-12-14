//go:build integration

package fetch

import (
	"os"
	"strings"
	"testing"
)

func TestContextDevFetchIntegration(t *testing.T) {
	key := os.Getenv("CONTEXT_DEV_API_KEY")
	if key == "" {
		t.Skip("CONTEXT_DEV_API_KEY not set")
	}
	const target = "https://docs.tinfoil.sh/guides/web-search"
	const expectedContent = "web_search_options"
	pages := NewContextDevFetcher(key).FetchURLs(t.Context(), []string{target})
	if len(pages) != 1 || pages[0].URL != target || !strings.Contains(pages[0].Content, expectedContent) {
		t.Fatal("expected the web search guide as Markdown with confirmed ZDR")
	}
}
