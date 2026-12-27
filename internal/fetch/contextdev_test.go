package fetch

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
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

func TestContextDevDownloadWithZDR(t *testing.T) {
	const requested = "https://example.com/report.pdf?year=2026"
	const finalURL = "https://cdn.example.com/report-2026.pdf"
	rawPDF := []byte("%PDF-1.7\n\x00\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n")
	sum := sha256.Sum256(rawPDF)
	wantSHA := hex.EncodeToString(sum[:])
	wantBase64 := base64.StdEncoding.EncodeToString(rawPDF)
	wrappedBase64 := wantBase64[:12] + "\r\n" + wantBase64[12:]
	longMarkdown := strings.Repeat("m", DefaultMaxContentLength+25)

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
			"url":      requested,
			"formats":  map[string]any{"bytes": true, "markdown": true},
			"zdr":      "enabled",
			"maxAgeMs": float64(0),
		}
		if !reflect.DeepEqual(body, want) {
			t.Errorf("unexpected download scrape request: %v", body)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Context-ZDR", "true")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"url": finalURL,
			"bytes": map[string]any{
				"requested": true,
				"success":   true,
				"data": map[string]any{
					"base64":      wrappedBase64,
					"contentType": " application/pdf ",
				},
			},
			"markdown": map[string]any{
				"requested": true,
				"success":   true,
				"data":      " " + longMarkdown + " ",
			},
			"cache_metadata": map[string]any{"status": "zdr", "age_ms": 0},
		})
	})

	inputURL := requested + "#page=3"
	got := f.DownloadURL(t.Context(), inputURL, DownloadOptions{})
	wantMarkdown, wantTruncated := TruncateTo(longMarkdown, DefaultMaxContentLength)
	want := DownloadResult{
		URL:         inputURL,
		FinalURL:    finalURL,
		Status:      FetchStatusCompleted,
		ContentType: "application/pdf",
		SizeBytes:   len(rawPDF),
		SHA256:      wantSHA,
		Base64:      wantBase64,
		Markdown:    wantMarkdown,
		Truncated:   wantTruncated,
	}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}

	for _, badURL := range []string{
		"https://user:password@example.com/report.pdf",
		"ftp://example.com/report.pdf",
		"example.com/report.pdf",
	} {
		rejected := f.DownloadURL(t.Context(), badURL, DownloadOptions{})
		if rejected.Status != FetchStatusFailed || rejected.URL != badURL || rejected.Error != fetchProviderError || rejected.Base64 != "" {
			t.Fatalf("expected invalid URL %q to fail without provider leakage, got %+v", badURL, rejected)
		}
	}
	if calls.Load() != 1 {
		t.Fatalf("expected invalid URLs not to reach Context.dev, got %d calls", calls.Load())
	}
}

func TestContextDevDownloadSucceedsWithoutMarkdownPreview(t *testing.T) {
	rawXLSX := []byte("PK\x03\x04binary-xlsx-bytes")
	sum := sha256.Sum256(rawXLSX)
	f := testContextDev(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Context-ZDR", "true")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"url": "https://example.com/sheet.xlsx",
			"bytes": map[string]any{
				"requested": true,
				"success":   true,
				"data": map[string]any{
					"base64":      base64.StdEncoding.EncodeToString(rawXLSX),
					"contentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
				},
			},
			"markdown": map[string]any{
				"requested":  true,
				"success":    false,
				"error_code": "UNSUPPORTED_FORMAT",
			},
			"cache_metadata": map[string]any{"status": "zdr", "age_ms": 0},
		})
	})

	got := f.DownloadURL(t.Context(), "https://example.com/sheet.xlsx", DownloadOptions{})
	if got.Status != FetchStatusCompleted || got.SizeBytes != len(rawXLSX) || got.SHA256 != hex.EncodeToString(sum[:]) || got.Markdown != "" || got.Truncated {
		t.Fatalf("expected binary download to succeed without markdown preview, got %+v", got)
	}
}

func TestContextDevDownloadAllowsLargeEnvelopeWhilePreservingFetchCap(t *testing.T) {
	raw := bytes.Repeat([]byte("A"), MaxDownloadBytes)
	encoded := base64.StdEncoding.EncodeToString(raw)
	largeMarkdown := strings.Repeat("M", 12*1024*1024)

	f := testContextDev(t, func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		formats, _ := req["formats"].(map[string]any)

		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Context-ZDR", "true")
		if formats["bytes"] == true {
			_, _ = fmt.Fprintf(w, `{"url":"https://example.com/dataset.bin","bytes":{"requested":true,"success":true,"data":{"base64":%q,"contentType":"application/octet-stream"}},"markdown":{"requested":true,"success":true,"data":%q},"cache_metadata":{"status":"zdr","age_ms":0}}`, encoded, largeMarkdown)
			return
		}
		_, _ = io.WriteString(w, scrapeResponse+strings.Repeat(" ", maxResponseBytes))
	})

	dl := f.DownloadURL(t.Context(), "https://example.com/dataset.bin", DownloadOptions{})
	if dl.Status != FetchStatusCompleted || dl.SizeBytes != MaxDownloadBytes || !dl.Truncated {
		t.Fatalf("expected 16 MiB download with 12 MiB markdown (~33.4 MiB envelope) to succeed under 48 MiB envelope cap, got status=%q err=%q size=%d truncated=%v", dl.Status, dl.Error, dl.SizeBytes, dl.Truncated)
	}

	scrape := f.FetchURLResults(t.Context(), []string{"https://example.com/page"})[0]
	if scrape.Status != FetchStatusFailed {
		t.Fatalf("expected normal markdown scrape over 8 MiB to still fail, got %+v", scrape)
	}
}

func TestContextDevDownloadRejectsUnconfirmedZDROrInvalidPayloads(t *testing.T) {
	validPayload := base64.StdEncoding.EncodeToString([]byte("id,value\n1,42\n"))
	buildBody := func(b64, cacheSection, bytesExtra string) string {
		return fmt.Sprintf(`{
			"url":"https://example.com/data.csv",
			"bytes":{"requested":true,%s"data":{"base64":%q,"contentType":"text/csv"}},
			"markdown":{"requested":true,"success":true,"data":"id,value"},
			"cache_metadata":{%s}
		}`, bytesExtra, b64, cacheSection)
	}
	validBody := buildBody(validPayload, `"status":"zdr","age_ms":0`, `"success":true,`)

	for _, tc := range []struct {
		name       string
		statusCode int
		header     string
		body       string
		opts       DownloadOptions
		wantErr    string
	}{
		{
			name:    "missing ZDR header",
			header:  "",
			body:    validBody,
			wantErr: fetchProviderError,
		},
		{
			name:    "negative ZDR header",
			header:  "false",
			body:    validBody,
			wantErr: fetchProviderError,
		},
		{
			name:       "non-200 response sanitizes error",
			statusCode: http.StatusForbidden,
			header:     "true",
			body:       `{"error_code":"ZDR_NOT_ENABLED","message":"secret-provider-detail"}`,
			wantErr:    fetchProviderError,
		},
		{
			name:    "standard cache status rejected",
			header:  "true",
			body:    buildBody(validPayload, `"status":"miss","age_ms":0`, `"success":true,`),
			wantErr: fetchProviderError,
		},
		{
			name:    "stale cache age rejected",
			header:  "true",
			body:    buildBody(validPayload, `"status":"zdr","age_ms":1`, `"success":true,`),
			wantErr: fetchProviderError,
		},
		{
			name:    "missing cache age rejected",
			header:  "true",
			body:    buildBody(validPayload, `"status":"zdr"`, `"success":true,`),
			wantErr: fetchProviderError,
		},
		{
			name:    "failed bytes format rejected",
			header:  "true",
			body:    buildBody(validPayload, `"status":"zdr","age_ms":0`, `"success":false,`),
			wantErr: fetchProviderError,
		},
		{
			name:    "unrequested bytes format rejected",
			header:  "true",
			body:    strings.Replace(validBody, `"requested":true`, `"requested":false`, 1),
			wantErr: fetchProviderError,
		},
		{
			name:    "corrupt base64 rejected",
			header:  "true",
			body:    buildBody("!!!not-base64!!!", `"status":"zdr","age_ms":0`, `"success":true,`),
			wantErr: fetchProviderError,
		},
		{
			name:    "empty base64 rejected",
			header:  "true",
			body:    buildBody("", `"status":"zdr","age_ms":0`, `"success":true,`),
			wantErr: EmptyContentError,
		},
		{
			name:    "exceeds caller max_bytes",
			header:  "true",
			body:    validBody,
			opts:    DownloadOptions{MaxBytes: 5},
			wantErr: DownloadTooLargeError,
		},
		{
			name:    "exceeds hard MaxDownloadBytes cap",
			header:  "true",
			body:    buildBody(base64.StdEncoding.EncodeToString(make([]byte, MaxDownloadBytes+1)), `"status":"zdr","age_ms":0`, `"success":true,`),
			opts:    DownloadOptions{MaxBytes: MaxDownloadBytes + 1024},
			wantErr: DownloadTooLargeError,
		},
		{
			name:    "oversized HTTP response envelope rejected",
			header:  "true",
			body:    validBody + strings.Repeat(" ", maxDownloadResponseBytes),
			wantErr: fetchProviderError,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := testContextDev(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if tc.header != "" {
					w.Header().Set("X-Context-ZDR", tc.header)
				}
				if tc.statusCode != 0 {
					w.WriteHeader(tc.statusCode)
				}
				_, _ = io.WriteString(w, tc.body)
			})
			result := f.DownloadURL(t.Context(), "https://example.com/data.csv", tc.opts)
			if result.Status != FetchStatusFailed || result.Error != tc.wantErr || result.Base64 != "" || result.SHA256 != "" || result.SizeBytes != 0 {
				t.Fatalf("unexpected result: %+v (want error %q)", result, tc.wantErr)
			}
		})
	}
}
