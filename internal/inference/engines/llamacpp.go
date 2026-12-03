package engines

import (
	"errors"
	"log/slog"
	"os/exec"
	"strconv"
	"sync"

	"github.com/lokeshMudhalvan/Max-AI/internal/helpers"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
)

var (
	llamaCppEngine            *LlamaCppEngine
	llamaCppOnce              sync.Once
	ErrModelGGUFFileNotExists = errors.New("model gguf file does not exist")
	ErrInvalidLlamaCppOptions = errors.New("invalid llama cpp options")
	ErrModelPathRequired      = errors.New("model path is a required option")
	ErrPortRequired           = errors.New("port to serve the model is a required option")
)

type LlamaCppEngineCreator struct{}

func (lc LlamaCppEngineCreator) CreateEngine() inference.InferenceEngine {
	return getLlamaCppEngine()
}

type LlamaCppEngine struct {
	// Map of gguf file name and ModelServer
	// In the future it might be changed to the map of file content hash and ModelServer, to have a true unique identity for each model
	servers map[string]inference.ModelServer
}

func getLlamaCppEngine() *LlamaCppEngine {
	llamaCppOnce.Do(func() {
		llamaCppEngine = newLlamaCppEngine()
	})
	return llamaCppEngine
}

func newLlamaCppEngine() *LlamaCppEngine {
	return &LlamaCppEngine{
		servers: make(map[string]inference.ModelServer),
	}
}

func (l *LlamaCppEngine) Stop() {
	for file, server := range l.servers {
		if err := server.Process.Kill(); err != nil {
			slog.Error("failed to kill model started by llama-server", "GGUF file", file, "error", err)
		}
	}
}

func (l *LlamaCppEngine) Status() {}

func (l *LlamaCppEngine) IsModelRunning(modelPath string) bool {
	file := helpers.GetFileName(modelPath)
	_, ok := l.servers[file]
	return ok
}

// TODO: Make the StopModel respect the context of the current jobs and not erase all the context
func (l *LlamaCppEngine) StopModel(file string) error {
	server, ok := l.servers[file]
	if !ok {
		slog.Warn("model to stop does not exist, skipping.", "model", file)
		return nil
	}
	if err := server.Process.Kill(); err != nil {
		return err
	}
	delete(l.servers, file)
	return nil
}

func (l *LlamaCppEngine) StartModel(opts requests.EngineOpts) error {
	options, ok := opts.(*LlamaCppOpts)
	if !ok {
		return ErrInvalidLlamaCppOptions
	}

	if err := options.Validate(); err != nil {
		slog.Error("Invalid llama cpp option was passed", "error", err)
		return ErrInvalidLlamaCppOptions
	}

	file := helpers.GetFileName(options.Modelpath)
	_, ok = l.servers[file]
	if ok {
		return nil
	}

	args := options.GenerateArgs()

	cmd := exec.Command(
		"llama-server",
		args...,
	)

	if err := cmd.Start(); err != nil {
		return err
	}
	server := inference.NewModelServer(file, cmd.Process, options.Host, options.Port)
	l.servers[file] = server

	return nil
}

func (l *LlamaCppEngine) GetAllModels() []string {
	var models []string
	for model := range l.servers {
		models = append(models, model)
	}
	return models
}

type LlamaCppOpts struct {
	Modelpath   string
	Host        string
	Port        int
	GPULayers   int
	ContextSize int
}

func (lo *LlamaCppOpts) Validate() error {
	if lo.Modelpath == "" {
		return ErrModelPathRequired
	}

	exists, err := lo.verifyModelGGUFPath(lo.Modelpath)
	if err != nil {
		return err
	}

	if !exists {
		return ErrModelGGUFFileNotExists
	}

	if lo.Port == 0 {
		return ErrPortRequired
	}
	return nil
}

func (lo *LlamaCppOpts) GenerateArgs() []string {
	var args []string

	args = append(args, "-m", lo.Modelpath, "--port", strconv.Itoa(lo.Port))

	if lo.Host != "" {
		args = append(args, "--host", lo.Host)
	} else {
		lo.Host = "127.0.0.1"
		args = append(args, "--host", lo.Host)
	}

	if lo.GPULayers > 0 {
		args = append(args, "--n-gpu-layers", strconv.Itoa(lo.GPULayers))
	}

	if lo.ContextSize > 0 {
		args = append(args, "--ctx-size", strconv.Itoa(lo.ContextSize))
	}
	return args
}

func (lo *LlamaCppOpts) GetModelPath() string {
	return lo.Modelpath
}

func (lo *LlamaCppOpts) verifyModelGGUFPath(modelPath string) (bool, error) {
	return helpers.FileExists(modelPath)
}
