package inference

import (
	"errors"
	"log/slog"
	"os/exec"
	"sync"

	"github.com/lokeshMudhalvan/Max-AI/internal/helpers"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

var (
	llamaCppEngine            *LlamaCppEngine
	llamaCppOnce              sync.Once
	ErrModelGGUFFileNotExists = errors.New("model gguf file does not exist")
)

type LlamaCppEngineCreator struct{}

func (lc LlamaCppEngineCreator) CreateEngine() InferenceEngine {
	return newLlamaCppEngine()
}

type LlamaCppEngine struct {
	// Map of gguf file name and ModelServer
	// In the future it might be changed tofthe map of file content hash and ModelServer, to have a true unique identity for each model
	models map[string]ModelServer
}

func GetLlamaCppEngine() *LlamaCppEngine {
	llamaCppOnce.Do(func() {
		llamaCppEngine = newLlamaCppEngine()
	})
	return llamaCppEngine
}

func newLlamaCppEngine() *LlamaCppEngine {
	return &LlamaCppEngine{
		models: make(map[string]ModelServer),
	}
}

// TODO: Modify to pass various opts to the loadModel method when starting llama-server
func (l *LlamaCppEngine) Start(job *workload.InferenceJob) error {
	if err := l.serveModel(job.GetRequest().Model); err != nil {
		return err
	}
	return nil
}

func (l *LlamaCppEngine) Stop() {
	for file, server := range l.models {
		if err := server.process.Kill(); err != nil {
			slog.Error("failed to kill model started by llama-server", "GGUF file", file, "error", err)
		}
	}
}

func (l *LlamaCppEngine) Status() {}

func (l *LlamaCppEngine) serveModel(modelPath string) error {
	exists, err := l.verifyModelGGUFPath(modelPath)
	if err != nil {
		return err
	}
	if !exists {
		return ErrModelGGUFFileNotExists
	}

	file := helpers.GetFileName(modelPath)
	_, ok := l.models[file]
	if ok {
		return nil
	}

	cmd := exec.Command(
		"llama-server",
		"-m",
		modelPath,
	)

	if err := cmd.Run(); err != nil {
		return err
	}
	NewModelServer(cmd.Process)
	l.models[file] = cmd.Process

	return nil
}

func (l *LlamaCppEngine) verifyModelGGUFPath(modelPath string) (bool, error) {
	return helpers.FileExists(modelPath)
}
