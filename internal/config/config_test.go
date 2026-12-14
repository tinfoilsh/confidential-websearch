package config

import (
	"os"
	"testing"

	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
)

func TestLoad_Defaults(t *testing.T) {
	envVars := []string{"EXA_API_KEY", "LISTEN_ADDR", "SAFEGUARD_MODEL", "ENABLE_PII_CHECK", "ENABLE_FETCH_INJECTION_CHECK", "ENABLE_SEARCH_INJECTION_CHECK", "INJECTION_CHECK_FAIL_CLOSED", "CONTROL_PLANE_URL", "USAGE_REPORTER_ID", "USAGE_REPORTER_SECRET", "USAGE_CONTEXT_SECRET"}
	originalValues := make(map[string]string)
	for _, key := range envVars {
		originalValues[key] = os.Getenv(key)
		os.Unsetenv(key)
	}
	defer func() {
		for key, val := range originalValues {
			if val != "" {
				os.Setenv(key, val)
			}
		}
	}()

	cfg := Load()

	if cfg.ListenAddr != ":8089" {
		t.Errorf("ListenAddr: expected ':8089', got '%s'", cfg.ListenAddr)
	}
	if cfg.SafeguardModel != safeguard.DefaultModel {
		t.Errorf("SafeguardModel: expected %q, got %q", safeguard.DefaultModel, cfg.SafeguardModel)
	}
	if !cfg.EnablePIICheck {
		t.Error("EnablePIICheck: expected true by default")
	}
	if !cfg.EnableFetchInjectionCheck {
		t.Error("EnableFetchInjectionCheck: expected true by default")
	}
	if !cfg.EnableSearchInjectionCheck {
		t.Error("EnableSearchInjectionCheck: expected true by default")
	}
	if cfg.InjectionCheckFailClosed {
		t.Error("InjectionCheckFailClosed: expected false by default")
	}
	if cfg.ExaAPIKey != "" {
		t.Errorf("ExaAPIKey: expected empty, got '%s'", cfg.ExaAPIKey)
	}
	if cfg.ControlPlaneURL != "https://api.tinfoil.sh" {
		t.Errorf("ControlPlaneURL: expected default control plane URL, got '%s'", cfg.ControlPlaneURL)
	}
	if cfg.UsageReporterID != "websearch-mcp" {
		t.Errorf("UsageReporterID: expected default reporter id, got '%s'", cfg.UsageReporterID)
	}
}

func TestLoad_CustomValues(t *testing.T) {
	t.Setenv("CONTEXT_DEV_API_KEY", "scrape-key")
	os.Setenv("EXA_API_KEY", "test-api-key")
	os.Setenv("LISTEN_ADDR", ":9000")
	os.Setenv("SAFEGUARD_MODEL", "custom-safeguard")
	os.Setenv("ENABLE_PII_CHECK", "false")
	os.Setenv("ENABLE_FETCH_INJECTION_CHECK", "false")
	os.Setenv("ENABLE_SEARCH_INJECTION_CHECK", "false")
	t.Setenv("INJECTION_CHECK_FAIL_CLOSED", "true")
	os.Setenv("CONTROL_PLANE_URL", "https://controlplane.example")
	os.Setenv("USAGE_REPORTER_ID", "reporter-id")
	os.Setenv("USAGE_REPORTER_SECRET", "secret")
	os.Setenv("USAGE_CONTEXT_SECRET", "context-secret")
	defer func() {
		os.Unsetenv("EXA_API_KEY")
		os.Unsetenv("LISTEN_ADDR")
		os.Unsetenv("SAFEGUARD_MODEL")
		os.Unsetenv("ENABLE_PII_CHECK")
		os.Unsetenv("ENABLE_FETCH_INJECTION_CHECK")
		os.Unsetenv("ENABLE_SEARCH_INJECTION_CHECK")
		os.Unsetenv("CONTROL_PLANE_URL")
		os.Unsetenv("USAGE_REPORTER_ID")
		os.Unsetenv("USAGE_REPORTER_SECRET")
		os.Unsetenv("USAGE_CONTEXT_SECRET")
	}()

	cfg := Load()

	if cfg.ExaAPIKey != "test-api-key" {
		t.Errorf("ExaAPIKey: expected 'test-api-key', got '%s'", cfg.ExaAPIKey)
	}
	if cfg.ContextDevAPIKey != "scrape-key" {
		t.Error("expected the separate Context.dev API key for fetching")
	}
	if cfg.ListenAddr != ":9000" {
		t.Errorf("ListenAddr: expected ':9000', got '%s'", cfg.ListenAddr)
	}
	if cfg.SafeguardModel != "custom-safeguard" {
		t.Errorf("SafeguardModel: expected 'custom-safeguard', got '%s'", cfg.SafeguardModel)
	}
	if cfg.EnablePIICheck {
		t.Error("EnablePIICheck: expected false")
	}
	if cfg.EnableFetchInjectionCheck {
		t.Error("EnableFetchInjectionCheck: expected false")
	}
	if cfg.EnableSearchInjectionCheck {
		t.Error("EnableSearchInjectionCheck: expected false")
	}
	if !cfg.InjectionCheckFailClosed {
		t.Error("InjectionCheckFailClosed: expected true")
	}
	if cfg.ControlPlaneURL != "https://controlplane.example" {
		t.Errorf("ControlPlaneURL: expected custom control plane URL, got '%s'", cfg.ControlPlaneURL)
	}
	if cfg.UsageReporterID != "reporter-id" {
		t.Errorf("UsageReporterID: expected custom reporter id, got '%s'", cfg.UsageReporterID)
	}
	if cfg.UsageReporterSecret != "secret" {
		t.Errorf("UsageReporterSecret: expected custom reporter secret, got '%s'", cfg.UsageReporterSecret)
	}
	if cfg.UsageContextSecret != "context-secret" {
		t.Errorf("UsageContextSecret: expected custom usage context secret, got '%s'", cfg.UsageContextSecret)
	}
}

func TestGetEnv_WithValue(t *testing.T) {
	os.Setenv("TEST_GET_ENV", "test-value")
	defer os.Unsetenv("TEST_GET_ENV")

	result := getEnv("TEST_GET_ENV", "fallback")
	if result != "test-value" {
		t.Errorf("expected 'test-value', got '%s'", result)
	}
}

func TestGetEnv_WithFallback(t *testing.T) {
	os.Unsetenv("TEST_GET_ENV_UNSET")

	result := getEnv("TEST_GET_ENV_UNSET", "fallback-value")
	if result != "fallback-value" {
		t.Errorf("expected 'fallback-value', got '%s'", result)
	}
}

func TestGetEnvBool_True(t *testing.T) {
	testCases := []string{"true", "True", "TRUE", "1"}
	for _, val := range testCases {
		os.Setenv("TEST_BOOL", val)
		result := getEnvBool("TEST_BOOL", false)
		if !result {
			t.Errorf("expected true for value '%s'", val)
		}
	}
	os.Unsetenv("TEST_BOOL")
}

func TestGetEnvBool_False(t *testing.T) {
	testCases := []string{"false", "False", "FALSE", "0"}
	for _, val := range testCases {
		os.Setenv("TEST_BOOL", val)
		result := getEnvBool("TEST_BOOL", true)
		if result {
			t.Errorf("expected false for value '%s'", val)
		}
	}
	os.Unsetenv("TEST_BOOL")
}

func TestGetEnvBool_Invalid(t *testing.T) {
	os.Setenv("TEST_BOOL", "invalid")
	defer os.Unsetenv("TEST_BOOL")

	resultTrue := getEnvBool("TEST_BOOL", true)
	if !resultTrue {
		t.Error("expected true fallback for invalid value")
	}

	resultFalse := getEnvBool("TEST_BOOL", false)
	if resultFalse {
		t.Error("expected false fallback for invalid value")
	}
}

func TestGetEnvBool_Unset(t *testing.T) {
	os.Unsetenv("TEST_BOOL_UNSET")

	resultTrue := getEnvBool("TEST_BOOL_UNSET", true)
	if !resultTrue {
		t.Error("expected true fallback when unset")
	}

	resultFalse := getEnvBool("TEST_BOOL_UNSET", false)
	if resultFalse {
		t.Error("expected false fallback when unset")
	}
}


