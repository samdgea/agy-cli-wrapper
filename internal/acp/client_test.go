package acp

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func fakeAgy(t *testing.T) string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("testdata", "fake_agy.py"))
	if err != nil {
		t.Skipf("fake agy unavailable: %v", err)
	}
	dst := filepath.Join(t.TempDir(), "fake-agy")
	if err := os.WriteFile(dst, src, 0o755); err != nil {
		t.Fatal(err)
	}
	return dst
}

func TestClientPromptRoundTrip(t *testing.T) {
	bin := fakeAgy(t)
	c := New(bin, t.TempDir(), nil)
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := c.Start(ctx); err != nil {
		t.Fatalf("start: %v", err)
	}
	sid, err := c.NewSession(ctx)
	if err != nil {
		t.Fatalf("new session: %v", err)
	}
	if sid != "sess-1" {
		t.Fatalf("session id: %q", sid)
	}
	var got strings.Builder
	stats, err := c.Prompt(ctx, sid, []ContentBlock{TextBlock("hi")}, func(s string) {
		got.WriteString(s)
	})
	if err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if got.String() != "Hello world" {
		t.Fatalf("text: %q", got.String())
	}
	if stats.StopReason != "end_turn" || !stats.TextEmitted {
		t.Fatalf("stats: %+v", stats)
	}
}
