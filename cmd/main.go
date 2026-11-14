package main

import (
	"fmt"
	"log/slog"
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
)

func main() {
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
}
