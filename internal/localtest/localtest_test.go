package localtest

import (
	"context"
	"testing"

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
