package scheduler

import (
	"errors"
	"log/slog"
	"math"
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/helpers"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

const (
	CONTEXT_WINDOW int64 = 2 << 30 // 2GiB
)

var ErrNoFreeGPUs = errors.New("no free GPU instances")

type PriorityBasedScheduler struct {
	engine     inference.InferenceEngine
	controller gpu.GPUController
	// map of modelPath to their own priority queues
	jobQueue map[string][]helpers.Queue[*workload.InferenceJob]
	// map of GPU instances to models running on the GPU instance. Models are represented by modelPaths
	gpuModels map[gpu.Instance][]string
	// map of modelPath to its score. Score is calculated based on priority of jobs scheduled for a model.
	modelScore map[string]int
}

func NewPriorityBasedSchedular(engine inference.InferenceEngine, controller gpu.GPUController) *PriorityBasedScheduler {
	return &PriorityBasedScheduler{
		engine:     engine,
		controller: controller,
		jobQueue:   make(map[string][]helpers.Queue[*workload.InferenceJob]),
	}
}

func (p *PriorityBasedScheduler) New(job workload.InferenceJob) error {
	modelPath := job.GetRequest().EngineOpts.GetModelPath()
	running := p.engine.IsModelRunning(modelPath)
	if !running {
		size, err := p.vramRequired(modelPath)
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
func (p *PriorityBasedScheduler) vramRequired(modelPath string) (int64, error) {
	// Assumes required VRAM to run the model is the sum of model weights and 2GB for context window
	stat, err := os.Stat(modelPath)
	if err != nil {
		return 0, err
	}
	return stat.Size() + CONTEXT_WINDOW, nil
}

// Method to choose the most desirable GPU to run the model on.
// Current logic chooses the GPU with least memory that can run the model
// or chooses the GPU with the least used memory to replace the existing model weigths.
func (p *PriorityBasedScheduler) chooseBestGPU(requiredMemory int64) (gpu.Instance, error) {
	instances, err := p.controller.GetInstances()
	if err != nil {
		slog.Error("no GPU instances found for the given controller.", "error", err)
		return nil, err
	}
	// Chooses the gpu with the least amount of memory that can run the model
	var leastFree uint64
	// Chooses the gpu with the least amount of used memory to remove existing model weights
	var leastUsed uint64
	freeMemMap := make(map[uint64]gpu.Instance)
	usedMemMap := make(map[uint64]gpu.Instance)
	leastFree = math.MaxUint64
	leastUsed = math.MaxUint64
	for _, instance := range instances {
		freeMemory, err := instance.FreeMemory()
		if err != nil {
			slog.Warn("could not list free memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		usedMemory, err := instance.UsedMemory()
		if err != nil {
			slog.Warn("could not list used memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		usedMemMap[usedMemory] = instance
		leastUsed = min(leastUsed, usedMemory)
		if freeMemory < uint64(requiredMemory) {
			continue
		}
		freeMemMap[freeMemory] = instance
		leastFree = min(leastFree, freeMemory)
	}

	if leastFree == math.MaxUint64 {
		return usedMemMap[leastUsed], ErrNoFreeGPUs
	}
	return freeMemMap[leastFree], nil
}

// Returns the string of modelPaths to be removed or an error if occured based on the memory to be freed.
func (p *PriorityBasedScheduler) removeModels(instance gpu.Instance, requiredMemory int64) error {
	var models []string
	var leastPriority int
	leastPriority = math.MaxInt
	for {
		freeMemory, err := instance.FreeMemory()
		if err != nil {
			return err
		}
		if freeMemory >= uint64(requiredMemory) {
			return nil
		}
		gpuModels := p.gpuModels[instance]
		var toRemove string
		for _, model := range gpuModels {
			priority := p.modelScore[model]
			if priority < leastPriority {
				leastPriority = priority
				toRemove = model
			}
		}
		models = append(models, toRemove)
	}
}
