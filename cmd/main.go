package main

import (
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"github.com/lokeshMudhalvan/Max-AI/internal/bootstrap"
	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

func main() {
	bootstrap.RegisterInferenceEngines()
	bootstrap.RegisterInferenceClients()
	opts := slog.HandlerOptions{
		AddSource: true,
		Level:     slog.LevelDebug,
	}

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &opts))
	slog.SetDefault(logger)

	controller, err := gpu.NewNvidiaGPUController()
	if err != nil {
		logger.Error("failed to instantiate GPU controller", "reason", err)
		os.Exit(1)
	}

	instances, err := controller.GetInstances()
	if err != nil {
		logger.Error("failed to get GPU instances", "reason", err)
		os.Exit(1)
	}
	for idx, instance := range instances {
		fmt.Println("Device", idx+1)
		uuid := instance.GetUUID()
		fmt.Println("UUID:", uuid)
		totalMem, err := instance.TotalMemory()
		if err != nil {
			logger.Error("failed not to fetch total memory of GPU", "UUID", uuid, "reason", err)
		}
		fmt.Println("Total Memory:", totalMem)
		freeMem, err := instance.FreeMemory()
		if err != nil {
			logger.Error("failed not to fetch free memory of GPU", "UUID", uuid, "reason", err)
		}
		fmt.Println("Free Memory:", freeMem)
		usedMem, err := instance.UsedMemory()
		if err != nil {
			logger.Error("failed not to fetch used memory of GPU", "UUID", uuid, "reason", err)
		}
		fmt.Println("Used Memory:", usedMem)
		fmt.Println("==================")
	}

	modelPath := "./gemma-4-12b-it-Q5_K_S.gguf"
	testRequest := requests.InferenceRequest{
		EngineOpts: &inference.LlamaCppOpts{
			Modelpath: modelPath,
			Port:      5003,
		},
	}
	inferenceJob := workload.NewInferenceJob(testRequest)
	cppEngine := inference.GetInferenceEngine("llamaCpp")
	if err := cppEngine.Start(inferenceJob); err != nil {
		logger.Error("failed to start cppEngine", "reason", err)
		os.Exit(1)
	}

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
	<-sigChan
	cppEngine.Stop()
}
