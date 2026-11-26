package bootstrap

import (
	"log/slog"

	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference/clients"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference/engines"
)

func RegisterInferenceEngines() {
	if err := inference.RegisterEngines("llamacpp", engines.LlamaCppEngineCreator{}); err != nil {
		slog.Error("failed to register engine creator", "engine", "llamacpp", "error", err)
	}
}

func RegisterInferenceClients() {
	if err := inference.RegisterClients("openai", clients.OpenAIClientCreator{}); err != nil {
		slog.Error("failed to register client creator", "client", "opneai", "error", err)
	}
}
