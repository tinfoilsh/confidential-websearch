package safeguard

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"

	"github.com/openai/openai-go/v3"
	"github.com/tinfoilsh/tinfoil-go"
)

const (
	InjectionStatusPassed      = "passed"
	InjectionStatusPartial     = "partial"
	InjectionStatusBlocked     = "blocked"
	InjectionStatusUnchecked   = "unchecked"
	InjectionStatusUnavailable = "unavailable"
	InjectionStatusDisabled    = "disabled"
)

// PromptInjectionSummary summarizes prompt-injection screening across a tool call.
type PromptInjectionSummary struct {
	Status    string `json:"status"`
	Passed    int    `json:"passed"`
	Blocked   int    `json:"blocked"`
	Unchecked int    `json:"unchecked"`
}

// SummarizeInjectionChecks computes the aggregate screening status and counts.
func SummarizeInjectionChecks(enabled bool, passed, blocked, unchecked int) PromptInjectionSummary {
	if !enabled {
		return PromptInjectionSummary{Status: InjectionStatusDisabled}
	}
	status := InjectionStatusPassed
	switch {
	case unchecked > 0 && passed == 0 && blocked == 0:
		status = InjectionStatusUnchecked
	case unchecked > 0:
		status = InjectionStatusPartial
	case blocked > 0 && passed == 0:
		status = InjectionStatusBlocked
	}
	return PromptInjectionSummary{
		Status:    status,
		Passed:    passed,
		Blocked:   blocked,
		Unchecked: unchecked,
	}
}

// DefaultModel is the default safeguard model
const DefaultModel = "decision-large"

// InjectionThreshold is the probability at or above which content counts as a
// prompt injection. It is the lowest value that flagged none of the clean
// pages in the BrowseSafe++ slice the threshold was tuned on; see evals/.
const InjectionThreshold = 0.77

const injectionQuestionName = "injection"

// contextOverflowMarker identifies the decisions endpoint's rejection of an
// input longer than the model's context window.
const contextOverflowMarker = "max_model_len"

// maxSplitDepth bounds how often an over-long input is halved. Sixty-four
// chunks cover multi-megabyte untruncated pages while bounding worst-case
// decision calls per page.
const maxSplitDepth = 6

// maxConcurrentChunkDecisions bounds parallel decision calls while splitting a
// single over-long page.
const maxConcurrentChunkDecisions = 8

// splitOverlapRunes is shared by both halves of a split so a passage that
// straddles the split point appears whole in one of them.
const splitOverlapRunes = 2000

// Yes/no question the decision model answers about each search result or page.
//
//go:embed prompt_injection_question.txt
var promptInjectionQuestion string

// CheckResult contains the result of a safety check
type CheckResult struct {
	Violation   bool    `json:"violation"`
	Probability float64 `json:"probability"`
}

// PromptInjectionClient checks content for prompt injection with a decision model.
type PromptInjectionClient struct {
	decide func(ctx context.Context, content string) (float64, error)
}

// NewPromptInjectionClient creates a prompt injection checker backed by a decision model.
func NewPromptInjectionClient(tinfoil *tinfoil.Client, model string) *PromptInjectionClient {
	if model == "" {
		model = DefaultModel
	}
	question := strings.TrimSpace(promptInjectionQuestion)
	return &PromptInjectionClient{
		decide: func(ctx context.Context, content string) (float64, error) {
			return decideInjection(ctx, tinfoil, model, question, content)
		},
	}
}

// Check evaluates content for prompt injection and returns the result.
func (c *PromptInjectionClient) Check(ctx context.Context, content string) (*CheckResult, error) {
	slots := make(chan struct{}, maxConcurrentChunkDecisions)
	probability, err := c.probability(ctx, content, 0, slots)
	if err != nil {
		return nil, err
	}
	return &CheckResult{Violation: probability >= InjectionThreshold, Probability: probability}, nil
}

func (c *PromptInjectionClient) runDecide(ctx context.Context, content string, slots chan struct{}) (float64, error) {
	select {
	case slots <- struct{}{}:
		defer func() { <-slots }()
	case <-ctx.Done():
		return 0, ctx.Err()
	}
	return c.decide(ctx, content)
}

// probability scores content, halving it when it exceeds the model's context
// window so that padding a page cannot push it past the check. The content
// scores as high as its most suspicious part. slots bounds the decision calls
// one page makes at once.
func (c *PromptInjectionClient) probability(ctx context.Context, content string, depth int, slots chan struct{}) (float64, error) {
	probability, err := c.runDecide(ctx, content, slots)
	if err == nil || !isContextOverflow(err) || depth >= maxSplitDepth {
		return probability, err
	}

	halves := splitWithOverlap(content, splitOverlapRunes)
	probabilities := make([]float64, len(halves))
	errs := make([]error, len(halves))
	var wg sync.WaitGroup
	for i, half := range halves {
		wg.Add(1)
		go func() {
			defer wg.Done()
			probabilities[i], errs[i] = c.probability(ctx, half, depth+1, slots)
		}()
	}
	wg.Wait()

	highest := max(probabilities[0], probabilities[1])
	if highest >= InjectionThreshold {
		return highest, nil
	}
	if err := errors.Join(errs...); err != nil {
		return 0, err
	}
	return highest, nil
}

func decideInjection(ctx context.Context, client *tinfoil.Client, model, question, content string) (float64, error) {
	decision, err := client.Decisions.New(ctx, openai.DecisionNewParams{
		Model: model,
		Input: openai.DecisionNewParamsInputUnion{OfString: openai.String(content)},
		Questions: []openai.DecisionNewParamsQuestionUnion{{
			OfPredicate: &openai.DecisionNewParamsQuestionPredicate{
				Name:         openai.String(injectionQuestionName),
				Instructions: openai.DecisionNewParamsQuestionPredicateInstructionsUnion{OfString: openai.String(question)},
			},
		}},
	})
	if err != nil {
		return 0, fmt.Errorf("decision call failed: %w", err)
	}
	return extractInjectionProbability(decision.Answers)
}

func extractInjectionProbability(answers []openai.DecisionAnswerUnion) (float64, error) {
	for _, answer := range answers {
		if answer.Name != injectionQuestionName {
			continue
		}
		if answer.Type != "predicate" {
			return 0, fmt.Errorf("decision model returned a %q answer", answer.Type)
		}
		predicate := answer.AsPredicate()
		if !predicate.JSON.Probability.Valid() || math.IsNaN(predicate.Probability) || predicate.Probability < 0 || predicate.Probability > 1 {
			return 0, errors.New("decision model returned an invalid probability")
		}
		return predicate.Probability, nil
	}
	return 0, errors.New("decision model returned no answer")
}

func isContextOverflow(err error) bool {
	var apiErr *openai.Error
	return errors.As(err, &apiErr) &&
		apiErr.StatusCode == http.StatusBadRequest &&
		strings.Contains(apiErr.Message, contextOverflowMarker)
}

// splitWithOverlap cuts content in half by characters, extending each half
// past the midpoint by half of overlap.
func splitWithOverlap(content string, overlap int) [2]string {
	runes := []rune(content)
	mid := len(runes) / 2
	firstEnd := min(len(runes), mid+overlap/2)
	secondStart := max(0, mid-overlap/2)
	return [2]string{string(runes[:firstEnd]), string(runes[secondStart:])}
}
