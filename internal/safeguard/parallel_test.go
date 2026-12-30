package safeguard

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

const deadlineTolerance = time.Second

type deadlineChecker struct {
	hasDeadline bool
	remaining   time.Duration
}

func (c *deadlineChecker) Check(ctx context.Context, _ string) (*CheckResult, error) {
	deadline, ok := ctx.Deadline()
	c.hasDeadline = ok
	if ok {
		c.remaining = time.Until(deadline)
	}
	return &CheckResult{}, nil
}

func TestCheckItemsAppliesRequestTimeout(t *testing.T) {
	checker := &deadlineChecker{}

	results := CheckItems(context.Background(), checker, []string{"content"})

	if len(results) != 1 || results[0].Err != nil {
		t.Fatalf("unexpected results: %+v", results)
	}
	if !checker.hasDeadline {
		t.Fatal("expected checker context to have a deadline")
	}
	assertRequestTimeout(t, checker.remaining)
}

func TestCheckDownloadOverlapsUnicodeBoundariesAndChecksTheTail(t *testing.T) {
	const marker = "screen this passage"
	const tail = "last line"
	unavailable := errors.New("classifier unavailable")
	var deadline time.Time
	client := &PromptInjectionClient{decide: func(ctx context.Context, part string) (float64, error) {
		if !utf8.ValidString(part) || utf8.RuneCountInString(part) > downloadChunkRunes {
			t.Fatal("invalid or oversized download segment")
		}
		got, ok := ctx.Deadline()
		if !ok || !deadline.IsZero() && !deadline.Equal(got) {
			t.Fatal("download segments must share one deadline")
		}
		deadline = got
		switch {
		case strings.Contains(part, marker):
			return InjectionThreshold, nil
		case strings.Contains(part, tail):
			return 0, unavailable
		}
		return 0, nil
	}}
	prefix := strings.Repeat("界", downloadChunkRunes-len(marker)/2)
	blocked, err := CheckDownload(t.Context(), client, prefix+marker)
	if err != nil || !blocked {
		t.Fatalf("missed passage across a segment boundary: blocked=%t err=%v", blocked, err)
	}

	deadline = time.Time{}
	blocked, err = CheckDownload(t.Context(), client, prefix+prefix+prefix+tail)
	if blocked || !errors.Is(err, unavailable) {
		t.Fatalf("missed classifier failure in the last segment: blocked=%t err=%v", blocked, err)
	}
}

func assertRequestTimeout(t *testing.T, remaining time.Duration) {
	t.Helper()
	if remaining < safeguardRequestTimeout-deadlineTolerance || remaining > safeguardRequestTimeout {
		t.Fatalf("expected timeout near %v, got %v", safeguardRequestTimeout, remaining)
	}
}
