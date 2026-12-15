package config

import (
	"os"
	"strconv"

	"github.com/tinfoilsh/confidential-websearch/internal/safeguard"
)

// Config holds the server configuration
type Config struct {
	TinfoilAPIKey              string
	ExaAPIKey                  string
	ContextDevAPIKey           string
	ControlPlaneURL            string
	UsageReporterID            string
	UsageReporterSecret        string
	UsageContextSecret         string
	ListenAddr                 string
	SafeguardModel             string
	PIIEnclave                 string
	PIIRepo                    string
	EnablePIICheck             bool
	EnableFetchInjectionCheck  bool
	EnableSearchInjectionCheck bool
	InjectionCheckFailClosed   bool
}

// Load creates a new config from environment variables
func Load() *Config {
	return &Config{
		TinfoilAPIKey:              os.Getenv("TINFOIL_API_KEY"),
		ExaAPIKey:                  os.Getenv("EXA_API_KEY"),
		ContextDevAPIKey:           os.Getenv("CONTEXT_DEV_API_KEY"),
		ControlPlaneURL:            getEnv("CONTROL_PLANE_URL", "https://api.tinfoil.sh"),
		UsageReporterID:            getEnv("USAGE_REPORTER_ID", "websearch-mcp"),
		UsageReporterSecret:        os.Getenv("USAGE_REPORTER_SECRET"),
		UsageContextSecret:         os.Getenv("USAGE_CONTEXT_SECRET"),
		ListenAddr:                 getEnv("LISTEN_ADDR", ":8089"),
		SafeguardModel:             getEnv("SAFEGUARD_MODEL", safeguard.DefaultModel),
		PIIEnclave:                 getEnv("PII_ENCLAVE", ""),
		PIIRepo:                    getEnv("PII_REPO", "tinfoilsh/confidential-pii-cpu"),
		EnablePIICheck:             getEnvBool("ENABLE_PII_CHECK", true),
		EnableFetchInjectionCheck:  getEnvBool("ENABLE_FETCH_INJECTION_CHECK", true),
		EnableSearchInjectionCheck: getEnvBool("ENABLE_SEARCH_INJECTION_CHECK", true),
		InjectionCheckFailClosed:   getEnvBool("INJECTION_CHECK_FAIL_CLOSED", false),
	}
}

func getEnv(key, fallback string) string {
	if val := os.Getenv(key); val != "" {
		return val
	}
	return fallback
}

func getEnvBool(key string, fallback bool) bool {
	val := os.Getenv(key)
	if val == "" {
		return fallback
	}
	parsed, err := strconv.ParseBool(val)
	if err != nil {
		return fallback
	}
	return parsed
}
