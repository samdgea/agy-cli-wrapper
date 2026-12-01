// agy-wrapper exposes the Antigravity CLI (`agy`) as an
// OpenAI-compatible HTTP endpoint.
//
//	POST /v1/chat/completions   (streaming + non-streaming, tool calling)
//	GET  /v1/models
//	GET  /health
//
// It drives the official `agy acp` (Agent Client Protocol) server, so
// requests run through Google's own binary and sign-in.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/samdgea/agy-cli-wrapper/internal/agent"
	"github.com/samdgea/agy-cli-wrapper/internal/server"
)

// version is stamped at release time via -ldflags "-X main.version=<semver>".
var version = "dev"

type config struct {
	host         string
	port         int
	agyBin       string
	workDir      string
	apiKey       string
	defaultModel string
	turnTimeout  time.Duration
	allowUnsafe  bool // bind non-loopback without an API key
}

func envOr(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func loadConfig() config {
	cfg := config{
		host:         envOr("AGY_WRAPPER_HOST", "127.0.0.1"),
		agyBin:       os.Getenv("AGY_BIN"),
		apiKey:       os.Getenv("AGY_WRAPPER_API_KEY"),
		defaultModel: os.Getenv("AGY_DEFAULT_MODEL"),
		turnTimeout:  10 * time.Minute,
		allowUnsafe:  os.Getenv("AGY_WRAPPER_ALLOW_UNSAFE_BIND") == "1",
	}
	cfg.port, _ = strconv.Atoi(envOr("AGY_WRAPPER_PORT", "8080"))
	if v := os.Getenv("AGY_WRAPPER_TIMEOUT_SECONDS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.turnTimeout = time.Duration(n) * time.Second
		}
	}
	home, _ := os.UserHomeDir()
	cfg.workDir = envOr("AGY_WRAPPER_WORKDIR", filepath.Join(home, ".agy-wrapper", "work"))

	flag.StringVar(&cfg.host, "host", cfg.host, "bind host")
	flag.IntVar(&cfg.port, "port", cfg.port, "bind port")
	flag.StringVar(&cfg.agyBin, "agy", cfg.agyBin, "path to the agy binary")
	flag.StringVar(&cfg.workDir, "workdir", cfg.workDir, "working directory for agy sessions")
	flag.StringVar(&cfg.defaultModel, "model", cfg.defaultModel, "default model when the request omits one")
	showVersion := flag.Bool("version", false, "print version and exit")
	flag.Parse()
	if *showVersion {
		fmt.Println("agy-wrapper", version)
		os.Exit(0)
	}
	if cfg.agyBin == "" {
		cfg.agyBin = findAgy(home)
	}
	return cfg
}

func findAgy(home string) string {
	if p, err := exec.LookPath("agy"); err == nil {
		return p
	}
	candidate := filepath.Join(home, ".local", "bin", "agy")
	if _, err := os.Stat(candidate); err == nil {
		return candidate
	}
	return ""
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func main() {
	log.SetFlags(log.LstdFlags)
	cfg := loadConfig()

	if cfg.agyBin == "" {
		log.Fatalf("agy binary not found. Install the Antigravity CLI first:\n  curl -fsSL https://antigravity.google/cli/install.sh | bash\nthen sign in once with `agy` (or `agy acp --login`).")
	}
	if !isLoopback(cfg.host) && cfg.apiKey == "" && !cfg.allowUnsafe {
		log.Fatalf("refusing to bind %s without AGY_WRAPPER_API_KEY set (set AGY_WRAPPER_ALLOW_UNSAFE_BIND=1 to override — not recommended)", cfg.host)
	}
	if err := os.MkdirAll(cfg.workDir, 0o755); err != nil {
		log.Fatalf("create workdir: %v", err)
	}

	worker := agent.NewWorker(cfg.agyBin, cfg.workDir, nil)
	defer worker.Close()

	srv := server.New(worker, server.Config{
		APIKey:       cfg.apiKey,
		DefaultModel: cfg.defaultModel,
		TurnTimeout:  cfg.turnTimeout,
		AgyBin:       cfg.agyBin,
		Version:      version,
	})

	addr := net.JoinHostPort(cfg.host, strconv.Itoa(cfg.port))
	httpSrv := &http.Server{Addr: addr, Handler: srv.Handler()}

	go func() {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
		<-sig
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(ctx)
	}()

	log.Printf("agy-wrapper %s listening on http://%s (agy: %s, workdir: %s, auth: %v)",
		version, addr, cfg.agyBin, cfg.workDir, cfg.apiKey != "")
	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("serve: %v", err)
	}
}
