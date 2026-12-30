package safeguard

import (
	"context"
	"errors"
	"sync"
	"time"
)

const safeguardRequestTimeout = time.Minute

// Checker defines the interface for safety checks
type Checker interface {
	Check(ctx context.Context, content string) (*CheckResult, error)
}

// Keep each download segment below the decisions HTTP body limit even
// after JSON escaping. Check handles smaller model context windows.
const downloadChunkRunes = 128 * 1024

// CheckDownload shares one deadline across overlapping segments. Checking
// them in order keeps the classifier's per-item concurrency bound intact.
func CheckDownload(ctx context.Context, checker Checker, text string) (bool, error) {
	ctx, cancel := context.WithTimeout(ctx, safeguardRequestTimeout)
	defer cancel()
	check := func(part string) (bool, error) {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		result, err := checker.Check(ctx, part)
		if err != nil {
			return false, err
		}
		if result == nil {
			return false, errors.New("missing download screening result")
		}
		return result.Violation, ctx.Err()
	}

	start, next, count := 0, 0, 0
	for offset := range text {
		if count == downloadChunkRunes-splitOverlapRunes {
			next = offset
		}
		if count == downloadChunkRunes {
			if blocked, err := check(text[start:offset]); blocked || err != nil {
				return blocked, err
			}
			start, count = next, splitOverlapRunes
		}
		count++
	}
	return check(text[start:])
}

// ItemResult contains the check result for a single item
type ItemResult struct {
	Index     int
	Violation bool
	Err       error
}

// CheckItems runs parallel safety checks on multiple items.
// Returns results in index order. On error, Err is set and Violation defaults to false.
func CheckItems(ctx context.Context, checker Checker, items []string) []ItemResult {
	if len(items) == 0 {
		return nil
	}

	results := make(chan ItemResult, len(items))
	var wg sync.WaitGroup

	for i, item := range items {
		wg.Add(1)
		go func(idx int, content string) {
			defer wg.Done()

			checkCtx, cancel := context.WithTimeout(ctx, safeguardRequestTimeout)
			defer cancel()

			check, err := checker.Check(checkCtx, content)
			if err != nil {
				results <- ItemResult{Index: idx, Err: err}
				return
			}

			results <- ItemResult{
				Index:     idx,
				Violation: check.Violation,
			}
		}(i, item)
	}

	go func() {
		wg.Wait()
		close(results)
	}()

	// Collect results in index order
	ordered := make([]ItemResult, len(items))
	for r := range results {
		ordered[r.Index] = r
	}

	return ordered
}
