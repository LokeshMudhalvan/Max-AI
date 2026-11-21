package scheduler

import (
	"errors"
	"log/slog"
	"math"
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

const (
	CONTEXT_WINDOW int64 = 2 << 30 // 2GiB
)

var ErrNoFreeGPUs = errors.New("no free GPU instances")

type PriorityBasedScheduler struct {
	job        workload.InferenceJob
	engine     inference.InferenceEngine
	controller gpu.GPUController
}

func NewPriorityBasedSchedular(job workload.InferenceJob, engine inference.InferenceEngine, controller gpu.GPUController) *PriorityBasedScheduler {
	return &PriorityBasedScheduler{
		job:        job,
		engine:     engine,
		controller: controller,
	}
}

func (p *PriorityBasedScheduler) New() error {
	running := p.engine.IsModelRunning(p.job.GetRequest().EngineOpts.GetModelPath())
	if !running {
		size, err := p.vramRequired()
		if err != nil {
			slog.Error("failed to compute required vram size to run the model", "error", err)
			return err
		}
		instance, err := p.chooseBestGPU(size)
		if err != nil {
			if errors.Is(err, ErrNoFreeGPUs) {
				// TODO: choose the models to be removed
			}
			return err
		}
	}
	return nil
}

func (p *PriorityBasedScheduler) Preempt() {
}

// approximately calculates the VRAM required to run the model required for the inference job
func (p *PriorityBasedScheduler) vramRequired() (int64, error) {
	// Assumes required VRAM to run the model is the sum of model weights and 2GB for context window
	path := p.job.GetRequest().EngineOpts.GetModelPath()
	stat, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return stat.Size() + CONTEXT_WINDOW, nil
}

// method to choose the most desirable GPU to run the model on
func (p *PriorityBasedScheduler) chooseBestGPU(requiredMemory int64) (gpu.Instance, error) {
	instances, err := p.controller.GetInstances()
	if err != nil {
		slog.Error("no GPU instances found for the given controller.", "error", err)
		return nil, err
	}
	// Chooses the gpu with the least amount of memory that can run the model
	var least uint64
	memMap := make(map[uint64]gpu.Instance)
	least = math.MaxUint64
	for _, instance := range instances {
		memory, err := instance.FreeMemory()
		if err != nil {
			slog.Warn("could not list free memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		if memory < uint64(requiredMemory) {
			continue
		}
		memMap[memory] = instance
		least = min(least, memory)
	}

	if least == math.MaxUint64 {
		return nil, ErrNoFreeGPUs
	}
	return memMap[least], nil
}
