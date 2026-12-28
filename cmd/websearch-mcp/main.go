package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/openai/openai-go/v3/option"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	log "github.com/sirupsen/logrus"
	"github.com/tinfoilsh/tinfoil-go"

	"github.com/tinfoilsh/confidential-websearch/internal/config"
	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/localtest"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/search"
	"github.com/tinfoilsh/confidential-websearch/internal/server"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
	"github.com/tinfoilsh/confidential-websearch/internal/usage"

	usagereporting "github.com/tinfoilsh/usage-reporting-go"
)

var (
	verbose = flag.Bool("v", false, "enable verbose logging")
	version = "dev"
)

func main() {
	localTestMode := localtest.Enabled()
	configureLogging(localTestMode)
	flag.Parse()
	if localTestMode && *verbose {
		log.SetLevel(log.DebugLevel)
	}

	cfg := config.Load()
	toolDescriptions, err := config.LoadToolDescriptions()
	if err != nil {
		log.Fatalf("Failed to load tool descriptions: %v", err)
	}
	reporter, err := newUsageReporter(cfg, localTestMode)
	if err != nil {
		log.Fatalf("Failed to create usage reporter: %v", err)
	}
	if reporter != nil {
		defer reporter.Close(context.Background())
	}

	var (
		svc          *tools.Service
		searcherName string
		recorder     *localtest.CallRecorder
	)

	if localTestMode {
		if os.Getenv("ENABLE_DOWNLOAD_TOOL") == "" {
			cfg.EnableDownloadTool = true
		}
		var piiRedactor safeguard.PIIRedactor
		if cfg.PIIEnclave != "" {
			pf, err := safeguard.NewPrivacyFilterClient(cfg.PIIEnclave, cfg.PIIRepo)
			if err != nil {
				log.Fatalf("Failed to create privacy filter PII client: %v", err)
			}
			piiRedactor = pf
		}
		svc, recorder = localtest.NewService(piiRedactor)
		searcherName = "local-test"
	} else {
		if cfg.TinfoilAPIKey == "" {
			log.Fatal("TINFOIL_API_KEY is required")
		}
		if strings.TrimSpace(cfg.ContextDevAPIKey) == "" {
			log.Fatal("CONTEXT_DEV_API_KEY is required")
		}
		client, err := tinfoil.NewClient(context.Background(), option.WithAPIKey(cfg.TinfoilAPIKey))
		if err != nil {
			log.Fatalf("Failed to create Tinfoil client: %v", err)
		}

		searcher, err := search.NewProvider(search.Config{
			ExaAPIKey: cfg.ExaAPIKey,
		})
		if err != nil {
			log.Fatalf("Failed to create search provider: %v", err)
		}

		fetcher := fetch.NewContextDevFetcher(cfg.ContextDevAPIKey)

		injectionClient := safeguard.NewPromptInjectionClient(client, cfg.SafeguardModel)

		if cfg.PIIEnclave == "" {
			log.Fatal("PII_ENCLAVE is required")
		}
		pf, err := safeguard.NewPrivacyFilterClient(cfg.PIIEnclave, cfg.PIIRepo)
		if err != nil {
			log.Fatalf("Failed to create privacy filter PII client: %v", err)
		}
		piiRedactor := safeguard.PIIRedactor(pf)

		svc = tools.NewService(searcher, fetcher, injectionClient, piiRedactor)
		searcherName = searcher.Name()
	}

	handler := mcp.NewStreamableHTTPHandler(func(r *http.Request) *mcp.Server {
		return server.NewMCPServer(svc, cfg, toolDescriptions, reporter, version, r)
	}, &mcp.StreamableHTTPOptions{Stateless: true})

	mux := http.NewServeMux()
	mux.Handle("/mcp", handler)
	mux.Handle("/metrics", promhttp.Handler())
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("OK"))
	})

	// /debug/last-call exposes the most recent SearchArgs and fetch URL list
	// seen by the fixture-mode service. It is only mounted when
	// LOCAL_TEST_MODE=1 so production deployments never leak request shape.
	if recorder != nil {
		mux.HandleFunc("/debug/last-call", func(w http.ResponseWriter, r *http.Request) {
			searchAt, query, opts := recorder.LastSearch()
			fetchAt, urls, fetchMaxChars := recorder.LastFetch()
			downloadAt, downloadURL, downloadMaxBytes := recorder.LastDownload()
			payload := map[string]any{
				"search": map[string]any{
					"observed_at":           searchAt.Format(time.RFC3339Nano),
					"query":                 query,
					"max_results":           opts.MaxResults,
					"max_content_chars":     opts.MaxContentCharacters,
					"content_mode":          string(opts.ContentMode),
					"user_location_country": opts.UserLocationCountry,
					"allowed_domains":       opts.AllowedDomains,
					"excluded_domains":      opts.ExcludedDomains,
					"category":              string(opts.Category),
					"start_published_date":  opts.StartPublishedDate,
					"end_published_date":    opts.EndPublishedDate,
				},
				"fetch": map[string]any{
					"observed_at":       fetchAt.Format(time.RFC3339Nano),
					"urls":              urls,
					"max_content_chars": fetchMaxChars,
				},
				"download": map[string]any{
					"observed_at": downloadAt.Format(time.RFC3339Nano),
					"url":         downloadURL,
					"max_bytes":   downloadMaxBytes,
				},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(payload)
		})
	}

	httpServer := &http.Server{
		Addr:         cfg.ListenAddr,
		Handler:      mux,
		ReadTimeout:  5 * time.Minute,
		WriteTimeout: 0,
	}

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		log.Infof("Starting websearch server on %s (search: %s)", cfg.ListenAddr, searcherName)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()

	<-sigChan
	log.Info("Shutting down...")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	httpServer.Shutdown(ctx)
}

func newUsageReporter(cfg *config.Config, localTestMode bool) (*usage.Reporter, error) {
	if localTestMode {
		return nil, nil
	}
	if cfg.UsageReporterSecret == "" {
		return nil, fmt.Errorf("USAGE_REPORTER_SECRET is required")
	}
	if cfg.UsageContextSecret == "" {
		return nil, fmt.Errorf("USAGE_CONTEXT_SECRET is required")
	}
	return usage.NewReporter(
		strings.TrimRight(cfg.ControlPlaneURL, "/")+usagereporting.IngestionPath,
		cfg.UsageReporterID,
		cfg.UsageReporterSecret,
		cfg.UsageContextSecret,
	)
}
