package agent

import (
	"context"
	"os"
	"path/filepath"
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

func testWorker(t *testing.T) *Worker {
	t.Helper()
	w := NewWorker(fakeAgy(t), t.TempDir(), nil)
	t.Cleanup(w.Close)
	return w
}

func TestWorkerChatAndSessionReuse(t *testing.T) {
	w := testWorker(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	res, err := w.Chat(ctx, "", []Message{{Role: "user", Text: "hi"}}, nil, "", nil)
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "Hello world" {
		t.Fatalf("text: %q", res.Text)
	}
	if res.SessionReuse {
		t.Fatal("first turn must not reuse a session")
	}

	msgs := []Message{
		{Role: "user", Text: "hi"},
		{Role: "assistant", Text: "Hello world"},
		{Role: "user", Text: "again"},
	}
	res2, err := w.Chat(ctx, "", msgs, nil, "", nil)
	if err != nil {
		t.Fatalf("chat 2: %v", err)
	}
	if !res2.SessionReuse {
		t.Fatal("second turn extending the first conversation must reuse the live session")
	}
}

func TestWorkerToolCalling(t *testing.T) {
	w := testWorker(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	tools := []ToolDef{{Name: "get_weather", Description: "weather lookup"}}
	res, err := w.Chat(ctx, "", []Message{{Role: "user", Text: "weather in Jakarta?"}}, tools, "", nil)
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if len(res.ToolCalls) != 1 {
		t.Fatalf("tool calls: %+v (text %q)", res.ToolCalls, res.Text)
	}
	tc := res.ToolCalls[0]
	if tc.Name != "get_weather" || tc.Arguments != `{"city":"Jakarta"}` {
		t.Fatalf("tool call: %+v", tc)
	}
	if tc.ID == "" {
		t.Fatal("tool call must carry a generated id")
	}
}

func TestWorkerListModels(t *testing.T) {
	w := testWorker(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	models := w.ListModels(ctx)
	if len(models) != 2 || models[0] != "gemini-test-1" {
		t.Fatalf("models: %v", models)
	}
}
