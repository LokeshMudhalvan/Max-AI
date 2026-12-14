package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/lokeshMudhalvan/Max-AI/internal/bootstrap"
	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference/clients"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference/engines"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/scheduler"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

// TODO: 1. Make current priority scheduler thread safe.
// 2. Start using priority classes
// 3. Implement data structure to hold jobs to run next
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

	modelPath := "/home/lokesh/llama.cpp/models/gemma-4-12b-it-Q5_K_S.gguf"
	modelPath1 := "/home/lokesh/llama.cpp/models/Qwen3.5-4B-BF16.gguf"
	testRequest := requests.InferenceRequest{
		EngineOpts: &engines.LlamaCppOpts{
			Modelpath: modelPath,
			Port:      5003,
		},
		ClientOpts: &clients.OpenAIClientOpts{
			Prompt:  "explain the tower of hanoi problem",
			BaseURL: "http://localhost:5003/v1",
		},
	}
	testRequest1 := requests.InferenceRequest{
		EngineOpts: &engines.LlamaCppOpts{
			Modelpath: modelPath1,
			Port:      5003,
		},
		ClientOpts: &clients.OpenAIClientOpts{
			Prompt:  "explain how to manage my gmail account",
			BaseURL: "http://localhost:5003/v1",
		},
	}
	inferenceJob := workload.NewInferenceJob(testRequest, context.TODO(), requests.PriorityLow)
	inferenceJob1 := workload.NewInferenceJob(testRequest1, context.TODO(), requests.PriorityCritical)
	cppEngine, err := inference.GetInferenceEngine("llamacpp")
	if err != nil {
		logger.Error("failed to get cppEngine", "reason", err)
		os.Exit(1)
	}
	client, err := inference.GetInferenceClient("openai")
	if err != nil {
		logger.Error("failed to get openai client", "reason", err)
		// cppEngine.Stop()
		os.Exit(1)
	}
	scheduler := scheduler.NewPriorityBasedSchedular(cppEngine, controller, client)
	go func() {
		if err := scheduler.New(inferenceJob); err != nil {
			logger.Error("failed to schedule job 1", "reason", err)
			// cppEngine.Stop()
			// os.Exit(1)
		}
		fmt.Println("completed job 1")
	}()
	time.After(1 * time.Second)
	go func() {
		if err := scheduler.New(inferenceJob1); err != nil {
			logger.Error("failed to schedule job 2", "reason", err)
			// cppEngine.Stop()
			// os.Exit(1)
		}
		fmt.Println("completed job 2")
	}()
	fmt.Println("schedule completed")
	// if err := cppEngine.Start(inferenceJob); err != nil {
	// 	logger.Error("failed to start cppEngine", "reason", err)
	// 	os.Exit(1)
	// }

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
	<-sigChan
	cppEngine.Stop()
}
