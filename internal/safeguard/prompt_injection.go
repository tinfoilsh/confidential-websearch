package safeguard

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/shared"
	log "github.com/sirupsen/logrus"
	"github.com/tinfoilsh/tinfoil-go"
)

// DefaultModel is the default safeguard model
const DefaultModel = "gpt-oss-safeguard-120b"

// safeguardTemperature forces deterministic classification responses.
const safeguardTemperature = 0.0

// System prompt for prompt-injection classification.
//
//go:embed prompt_injection_policy.txt
var promptInjectionPolicy string

// CheckResult contains the result of a safety check
type CheckResult struct {
	Violation bool   `json:"violation"`
	Rationale string `json:"rationale"`
}

// checkResultSchema is the JSON schema for structured output enforcement
var checkResultSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"violation": map[string]any{
			"type":        "boolean",
			"description": "Whether the content violates the policy",
		},
		"rationale": map[string]any{
			"type":        "string",
			"description": "Brief explanation of the classification decision",
		},
	},
	"required":             []string{"violation", "rationale"},
	"additionalProperties": false,
}

// PromptInjectionClient checks content for prompt injection via the safeguard LLM.
type PromptInjectionClient struct {
	tinfoil *tinfoil.Client
	model   string
}

// NewPromptInjectionClient creates a prompt injection checker backed by the safeguard LLM.
func NewPromptInjectionClient(tinfoil *tinfoil.Client, model string) *PromptInjectionClient {
	if model == "" {
		model = DefaultModel
	}
	return &PromptInjectionClient{tinfoil: tinfoil, model: model}
}

// Check evaluates content for prompt injection and returns the result.
func (c *PromptInjectionClient) Check(ctx context.Context, content string) (*CheckResult, error) {
	resp, err := c.tinfoil.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
		Model: shared.ChatModel(c.model),
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(promptInjectionPolicy),
			openai.UserMessage(content),
		},
		Temperature: openai.Float(safeguardTemperature),
		ResponseFormat: openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &openai.ResponseFormatJSONSchemaParam{
				JSONSchema: openai.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:   "check_result",
					Schema: checkResultSchema,
					Strict: openai.Bool(true),
				},
			},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("safeguard call failed: %w", err)
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("safeguard returned no response")
	}

	respContent := resp.Choices[0].Message.Content
	log.Debugf("Safeguard response: len=%d", len(respContent))

	var result CheckResult
	if err := json.Unmarshal([]byte(respContent), &result); err != nil {
		return nil, fmt.Errorf("failed to parse safeguard response: %w", err)
	}

	return &result, nil
}
