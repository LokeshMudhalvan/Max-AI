package scheduler

import (
	"container/heap"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/helpers"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

const (
	CONTEXT_WINDOW int64 = 2 << 30 // 2GiB
)

var (
	ErrNoFreeGPUs = errors.New("no free GPU instances")
	ErrNoGPUsFit  = errors.New("no GPU has enough total memory to fit model weights and context window")
)

// A job runs to completion unless a higher priority job is scheduled
type PriorityBasedScheduler struct {
	engine     inference.InferenceEngine
	controller gpu.GPUController
	client     inference.Client
	// map of modelPath to their own priority queues
	jobQueue map[string]map[requests.PriorityClass]*helpers.Queue[*workload.InferenceJob]
	// array of currently running jobs
	running []*workload.InferenceJob
	// map of GPU instances to models running on the GPU instance. Models are represented by modelPaths
	gpuModels map[gpu.Instance][]string
	// map of modelPath to its score. Score is calculated based on priority of jobs scheduled for a model.
	modelScore map[string]int
}

func NewPriorityBasedSchedular(engine inference.InferenceEngine, controller gpu.GPUController, client inference.Client) *PriorityBasedScheduler {
	return &PriorityBasedScheduler{
		engine:     engine,
		controller: controller,
		jobQueue:   make(map[string]map[requests.PriorityClass]*helpers.Queue[*workload.InferenceJob]),
		client:     client,
	}
}

// TODO: 1.Keep track of currently running jobs
// 2. Figure out how to ensure a job is completed
// 3. Implement killing of a process (such as a model server)
// 4. Dynamic priority class update based on how long a request/job has been waiting
// 5. Checkpointing the kv cache or other methods to resume inference even after shutting down the server must be explored as well
func (p *PriorityBasedScheduler) New(job *workload.InferenceJob) error {
	engineOpts := job.GetRequest().EngineOpts
	modelPath := engineOpts.GetModelPath()
	priority := job.GetPriority()

	if !p.doesModelEntryExist(modelPath) {
		p.jobQueue[modelPath] = make(map[requests.PriorityClass]*helpers.Queue[*workload.InferenceJob])
	}

	if !p.doesPriorityEntryExist(modelPath, priority) {
		p.jobQueue[modelPath][priority] = helpers.NewQueue[*workload.InferenceJob]()
	}

	p.jobQueue[modelPath][priority].Enqueue(job)

	p.computeModelScores(priority, modelPath)

	if err := p.runModelsOnPriority(engineOpts); err != nil {
		return err
	}

	res, err := p.client.Serve(job.GetRequest().ClientOpts, engineOpts.GetModelPath())
	if err != nil {
		return err
	}
	fmt.Println(res)
	return nil
}

func (p *PriorityBasedScheduler) Preempt() {
}

// Decides which model to run based on priority, and runs them
func (p *PriorityBasedScheduler) runModelsOnPriority(opts requests.EngineOpts) error {
	var priorities modelPriorityQueue

	for k, v := range p.modelScore {
		// Enter negative score as the heap implementation is a min heap
		mp := newModelPriority(k, -v)
		priorities = append(priorities, mp)
	}
	heap.Init(&priorities)

	for priorities.Len() > 0 {
		mp, ok := priorities.Pop().(modelPriority)
		if !ok {
			return fmt.Errorf("failed to type cast to modelPriority")
		}
		modelPath := mp.model
		running := p.engine.IsModelRunning(modelPath)
		if !running {
			size, err := p.vramRequired(modelPath)
			if err != nil {
				slog.Error("failed to compute required vram size to run the model", "error", err)
				return err
			}
			instance, remove, err := p.chooseBestGPU(size)
			if err != nil {
				return err
			}
			if remove {
				if err = p.removeModels(instance, size); err != nil {
					return err
				}
			}
			if err = p.engine.StartModel(opts); err != nil {
				slog.Error("failed to start LLM model", "modelPath", modelPath, "error", err)
				return err
			}
		}
	}
	return nil
}

// Score is calculated each time a new job is scheduled
func (p *PriorityBasedScheduler) computeModelScores(priority requests.PriorityClass, modelPath string) {
	_, ok := p.modelScore[modelPath]
	if !ok {
		p.modelScore[modelPath] = 0
	}
	p.modelScore[modelPath] += int(priority)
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
// Returns the GPU instance to schedule on, if existing models have to removed, and error
func (p *PriorityBasedScheduler) chooseBestGPU(requiredMemory int64) (gpu.Instance, bool, error) {
	instances, err := p.controller.GetInstances()
	if err != nil {
		slog.Error("no GPU instances found for the given controller.", "error", err)
		return nil, false, err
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
		totalMemory, err := instance.TotalMemory()
		if err != nil {
			slog.Warn("could not list total memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		if totalMemory < uint64(requiredMemory) {
			continue
		}
		usedMemMap[usedMemory] = instance
		leastUsed = min(leastUsed, usedMemory)
		if freeMemory < uint64(requiredMemory) {
			continue
		}
		freeMemMap[freeMemory] = instance
		leastFree = min(leastFree, freeMemory)
	}
	if leastUsed == math.MaxUint64 && leastFree == math.MaxUint64 {
		slog.Error("no GPUs can fit the model", "error", err)
		return nil, false, ErrNoGPUsFit
	}
	if leastFree == math.MaxUint64 {
		return usedMemMap[leastUsed], true, ErrNoFreeGPUs
	}
	return freeMemMap[leastFree], false, nil
}

// Returns the string of modelPaths to be removed or an error if occured based on the memory to be freed.
func (p *PriorityBasedScheduler) removeModels(instance gpu.Instance, requiredMemory int64) error {
	var priorities modelPriorityQueue

	gpuModels := p.gpuModels[instance]
	for _, model := range gpuModels {
		score := p.modelScore[model]
		mp := newModelPriority(model, score)
		priorities = append(priorities, mp)
		// if priority < leastPriority {
		// 	leastPriority = priority
		// 	toRemove = model
		// }
	}
	heap.Init(&priorities)

	for {
		freeMemory, err := instance.FreeMemory()
		if err != nil {
			return err
		}
		if freeMemory >= uint64(requiredMemory) {
			return nil
		}
		mp, ok := priorities.Pop().(modelPriority)
		if !ok {
			return fmt.Errorf("failed to type cast to modelPriority")
		}
		if err = p.engine.StopModel(helpers.GetFileName(mp.model)); err != nil {
			return err
		}
	}
}

func (p *PriorityBasedScheduler) doesModelEntryExist(modelPath string) bool {
	_, ok := p.jobQueue[modelPath]
	return ok
}

func (p *PriorityBasedScheduler) doesPriorityEntryExist(modelPath string, priority requests.PriorityClass) bool {
	_, ok := p.jobQueue[modelPath][priority]
	return ok
}
