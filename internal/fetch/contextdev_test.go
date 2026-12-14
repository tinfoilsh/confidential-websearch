package fetch

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/context-dot-dev/context-go-sdk/v2/option"
)

const scrapeResponse = `{
	"url":"https://example.com/final",
	"markdown":{"requested":true,"success":true,"data":" # Example\n"},
	"cache_metadata":{"status":"zdr","age_ms":0}
}`

func testContextDev(t *testing.T, handler http.HandlerFunc) *ContextDevFetcher {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return newContextDevFetcher("scrape-key", option.WithBaseURL(server.URL+"/v1/"))
}

func TestContextDevFetchWithZDR(t *testing.T) {
	const page = "https://example.com/article?id=1&lang=en"
	const denied = "https://example.com/denied"
	var calls atomic.Int32
	f := testContextDev(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodPost || r.URL.RequestURI() != "/v1/web/scrape" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL)
		}
		if r.Header.Get("Authorization") != "Bearer scrape-key" || r.Header.Get("x-api-key") != "" {
			t.Error("expected only the Context.dev bearer credential")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		want := map[string]any{
			"url": page, "formats": map[string]any{"markdown": true},
			"zdr": "enabled", "maxAgeMs": float64(0),
		}
		if body["url"] == denied {
			want["url"] = denied
		}
		if !reflect.DeepEqual(body, want) {
			t.Errorf("unexpected scrape request: %v", body)
		}
		w.Header().Set("Content-Type", "application/json")
		if body["url"] == denied {
			w.WriteHeader(http.StatusForbidden)
			io.WriteString(w, `{"error_code":"ZDR_NOT_ENABLED","message":"private details"}`)
			return
		}
		w.Header().Set("X-Context-ZDR", "true")
		io.WriteString(w, scrapeResponse)
	})

	urls := []string{page + "#heading", denied, page, "https://user:password@example.com/"}
	got := f.FetchURLResults(t.Context(), urls)
	want := []URLResult{
		{URL: urls[0], Status: FetchStatusCompleted, Content: "# Example"},
		{URL: denied, Status: FetchStatusFailed, Error: fetchProviderError},
		{URL: page, Status: FetchStatusCompleted, Content: "# Example"},
		{URL: urls[3], Status: FetchStatusFailed, Error: fetchProviderError},
	}
	if !slices.Equal(got, want) || calls.Load() != 2 {
		t.Fatalf("got %+v after %d scrapes, want %+v after two", got, calls.Load(), want)
	}
}

func TestContextDevRejectsUnconfirmedOrFailedScrapes(t *testing.T) {
	for _, tc := range []struct {
		name, header, body string
	}{
		{"missing header", "", scrapeResponse},
		{"negative header", "false", scrapeResponse},
		{"standard cache", "true", strings.Replace(scrapeResponse, `"zdr"`, `"miss"`, 1)},
		{"stale copy", "true", strings.Replace(scrapeResponse, `"age_ms":0`, `"age_ms":1`, 1)},
		{"missing age", "true", strings.Replace(scrapeResponse, `,"age_ms":0`, "", 1)},
		{"failed format", "true", strings.Replace(scrapeResponse, `"success":true`, `"success":false`, 1)},
		{"empty markdown", "true", strings.Replace(scrapeResponse, "# Example", "", 1)},
		{"oversized response", "true", scrapeResponse + strings.Repeat(" ", maxResponseBytes)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := testContextDev(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if tc.header != "" {
					w.Header().Set("X-Context-ZDR", tc.header)
				}
				io.WriteString(w, tc.body)
			})
			result := f.FetchURLResults(t.Context(), []string{"https://example.com"})[0]
			if result.Status != FetchStatusFailed || result.Content != "" || result.Error == "" {
				t.Fatalf("unexpected result: %+v", result)
			}
		})
	}
}
