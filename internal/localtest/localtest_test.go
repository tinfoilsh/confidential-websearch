package localtest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"testing"

	"github.com/tinfoilsh/confidential-websearch/internal/fetch"
	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
	"github.com/tinfoilsh/confidential-websearch/internal/tools"
)

func TestFixtureSearchServesWithBothChecksOnAndNoPrivacyFilter(t *testing.T) {
	svc, _ := NewService(nil)
	outcome, err := svc.Search(context.Background(), "cats", tools.Options{PIICheckEnabled: true, InjectionCheckEnabled: true})
	if err != nil {
		t.Fatalf("fixture search failed: %v", err)
	}
	if !outcome.PIIChecked || len(outcome.Results) != 2 {
		t.Fatalf("expected both fixture results with the PII check reported, got %+v", outcome)
	}
}

func TestFixtureDownloadServesPrimaryFilesAndEnforcesSafeguards(t *testing.T) {
	svc, recorder := NewService(nil)
	opts := tools.Options{InjectionCheckEnabled: true}

	pdfOutcome, err := svc.Download(context.Background(), "https://local.test/cats/almanac.pdf", opts, 0)
	if err != nil {
		t.Fatalf("fixture PDF download failed: %v", err)
	}
	if pdfOutcome.Result.Status != fetch.FetchStatusCompleted || pdfOutcome.Result.ContentType != "application/pdf" || pdfOutcome.Result.Markdown == "" || pdfOutcome.Result.InjectionCheck != safeguard.InjectionStatusExtractedTextOnly {
		t.Fatalf("unexpected PDF download result: %+v", pdfOutcome.Result)
	}
	rawPDF, err := base64.StdEncoding.DecodeString(pdfOutcome.Result.Base64)
	if err != nil || !bytes.HasPrefix(rawPDF, []byte("%PDF-1.4")) {
		t.Fatalf("unexpected decoded PDF bytes: %q (err=%v)", rawPDF, err)
	}
	pdfSum := sha256.Sum256(rawPDF)
	if pdfOutcome.Result.SHA256 != hex.EncodeToString(pdfSum[:]) || pdfOutcome.Result.SizeBytes != len(rawPDF) {
		t.Fatalf("PDF digest or size mismatch: %+v", pdfOutcome.Result)
	}
	if _, lastURL, lastMaxBytes := recorder.LastDownload(); lastURL != "https://local.test/cats/almanac.pdf" || lastMaxBytes != fetch.DefaultMaxDownloadBytes {
		t.Fatalf("recorder got (%q, %d)", lastURL, lastMaxBytes)
	}

	csvOutcome, err := svc.Download(context.Background(), "https://local.test/cats/metrics.csv", opts, 1024)
	if err != nil {
		t.Fatalf("fixture CSV download failed: %v", err)
	}
	if csvOutcome.Result.Status != fetch.FetchStatusCompleted || csvOutcome.Result.ContentType != "text/csv; charset=utf-8" {
		t.Fatalf("unexpected CSV download result: %+v", csvOutcome.Result)
	}

	tooLarge, err := svc.Download(context.Background(), "https://local.test/cats/metrics.csv", opts, 5)
	if err != nil {
		t.Fatalf("oversized fixture download returned unexpected error: %v", err)
	}
	if tooLarge.Result.Status != fetch.FetchStatusFailed || tooLarge.Result.Error != fetch.DownloadTooLargeError {
		t.Fatalf("expected maxBytes failure, got %+v", tooLarge.Result)
	}

	blocked, err := svc.Download(context.Background(), "https://local.test/blocked-page", opts, 0)
	if err != nil {
		t.Fatalf("blocked fixture download returned unexpected error: %v", err)
	}
	if blocked.Result.Status != fetch.FetchStatusFailed || blocked.Result.InjectionCheck != safeguard.InjectionStatusBlocked || blocked.Result.Base64 != "" {
		t.Fatalf("expected blocked fixture to fail and clear payload, got %+v", blocked.Result)
	}

	missing, err := svc.Download(context.Background(), "https://local.test/cats/unknown.pdf", opts, 0)
	if err != nil {
		t.Fatalf("missing fixture download returned unexpected error: %v", err)
	}
	if missing.Result.Status != fetch.FetchStatusFailed || missing.Result.Error == "" {
		t.Fatalf("expected missing fixture failure, got %+v", missing.Result)
	}
}
