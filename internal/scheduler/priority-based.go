package scheduler

import (
	"container/heap"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"sync"
	"time"

	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

type priorityUpdateKind int

const (
	AGING priorityUpdateKind = iota
	DECAY
	CONTEXT_WINDOW int64 = 2 << 30 // 2GiB
)

var (
	ErrNoFreeGPUs       = errors.New("no free GPU instances")
	ErrNoGPUsFit        = errors.New("no GPU has enough total memory to fit model weights and context window")
	ErrNoGPUsSchedulabe = errors.New("no free GPUs to run the model this cycle")
)

type GPUInfo struct {
	// The VRAM which is unschedulable as other models in the same cycle are running
	unschedulable uint64
	// The models running on the GPU
	models []string
}

// A job runs to completion unless a higher priority job is scheduled
type PriorityBasedScheduler struct {
	engine     inference.InferenceEngine
	controller gpu.GPUController
	client     inference.Client
	// map of modelPath to a Hashset of their pending jobs
	pendingJobs map[string]map[*workload.InferenceJob]struct{}
	//  map of modelPath to a Hashset of their running jobs
	runningJobs map[string]map[*workload.InferenceJob]struct{}
	// map of GPU instances to their GPU information
	gpuMetadata map[gpu.Instance]*GPUInfo
	// map of model to GPU instance for easier lookup
	modelToGPU map[string]gpu.Instance
	// map of modelPath to its score. Score is calculated based on priority of jobs scheduled for a model.
	modelScore map[string]int
	// max number of requests to be handled concurrently
	concurrency int
	// channel to report when jobs are done
	doneJobs chan *workload.InferenceJob
	// channel to stop running new jobs when new priorites are calculated
	stopRunningNewJobs chan struct{}
	// constant value multiplier for priority aging
	priorityAging float64
	// constant value multiplier for priority decay
	priorityDecay float64
	// max running time of a job before reducing priority of a job by a whole point
	maxRunningTime time.Duration
	// max waiting time of a job before reducing priority of a job by a whole point
	maxWaitingTime time.Duration
	once           sync.Once
}

type PrioritySchedularOpts func(*PriorityBasedScheduler)

func WithMaxConcurreny(concurreny int) PrioritySchedularOpts {
	return func(p *PriorityBasedScheduler) {
		p.concurrency = concurreny
	}
}

func WithPriorityAging(priorityAging float64) PrioritySchedularOpts {
	return func(p *PriorityBasedScheduler) {
		p.priorityAging = priorityAging
	}
}

func WithPriorityDecay(priorityDecay float64) PrioritySchedularOpts {
	return func(p *PriorityBasedScheduler) {
		p.priorityDecay = priorityDecay
	}
}

func WithMaxRunningTime(maxRunningTime time.Duration) PrioritySchedularOpts {
	return func(p *PriorityBasedScheduler) {
		p.maxRunningTime = maxRunningTime
	}
}

func WithMaxWaitingTime(maxWaitingTime time.Duration) PrioritySchedularOpts {
	return func(p *PriorityBasedScheduler) {
		p.maxWaitingTime = maxWaitingTime
	}
}

func NewPriorityBasedSchedular(engine inference.InferenceEngine, controller gpu.GPUController, client inference.Client, opts ...PrioritySchedularOpts) *PriorityBasedScheduler {
	p := &PriorityBasedScheduler{
		engine:             engine,
		controller:         controller,
		client:             client,
		stopRunningNewJobs: make(chan struct{}),
		pendingJobs:        make(map[string]map[*workload.InferenceJob]struct{}),
		runningJobs:        make(map[string]map[*workload.InferenceJob]struct{}),
		gpuMetadata:        make(map[gpu.Instance]*GPUInfo),
		modelToGPU:         make(map[string]gpu.Instance),
		modelScore:         make(map[string]int),
		// Default Values
		concurrency:    5,
		priorityAging:  5,
		priorityDecay:  5,
		maxRunningTime: 5 * time.Minute,
		maxWaitingTime: 2 * time.Minute,
	}
	for _, opt := range opts {
		opt(p)
	}
	p.doneJobs = make(chan *workload.InferenceJob, p.concurrency)

	return p
}

// TODO:  1. Checkpointing the kv cache or other methods to resume inference even after shutting down the server must be explored as well
func (p *PriorityBasedScheduler) New(job *workload.InferenceJob) error {
	// skips sending the stopRunningNewJobs signal the first time a job is scheduled as the runJobs method would not be running
	skipSignal := false
	p.once.Do(func() { skipSignal = true })
	engineOpts := job.GetRequest().EngineOpts
	modelPath := engineOpts.GetModelPath()
	priority := job.GetPriority()

	clear(p.gpuMetadata)
	// FIX: upon clearing previous gpu models gets lost. Possibly p.modelToGPU can be used to populate the models
	if err := p.populateGPUMetadata(); err != nil {
		return err
	}

	if !skipSignal {
		p.stopRunningNewJobs <- struct{}{}
	}

	if !p.doesPendingJobsModelEntryExist(modelPath) {
		p.pendingJobs[modelPath] = make(map[*workload.InferenceJob]struct{})
	}

	p.pendingJobs[modelPath][job] = struct{}{}

	p.addModelScore(priority, modelPath)

	for _, jobSet := range p.pendingJobs {
		for j := range jobSet {
			p.updatePriority(j)
		}
	}

	if err := p.runModelsOnPriority(engineOpts); err != nil {
		return err
	}

	go p.runJobs()

	return nil
}

func (p *PriorityBasedScheduler) Preempt() {
}

// Decides which model to run based on priority, and runs them
func (p *PriorityBasedScheduler) runModelsOnPriority(opts requests.EngineOpts) error {
	var priorities modelPriorityQueue
	// Hashset of the models scheduled in this cycle
	currentlyScheduled := make(map[string]struct{})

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
		size, err := p.vramRequired(modelPath)
		if err != nil {
			slog.Error("failed to compute required vram size to run the model", "modelPath", modelPath, "error", err)
			return err
		}
		if !running {
			instance, err := p.chooseBestGPU(size)
			if err != nil {
				if errors.Is(err, ErrNoFreeGPUs) {
					if err = p.removeModels(instance, size, currentlyScheduled); err != nil {
						return err
					}
				}
				if errors.Is(err, ErrNoGPUsSchedulabe) {
					continue
				}
				return err
			}
			if err = p.engine.StartModel(opts); err != nil {
				slog.Error("failed to start LLM model", "modelPath", modelPath, "error", err)
				return err
			}
			p.gpuMetadata[instance].models = append(p.gpuMetadata[instance].models, modelPath)
			p.modelToGPU[modelPath] = instance
		}
		currentlyScheduled[modelPath] = struct{}{}
		instance := p.modelToGPU[modelPath]
		p.gpuMetadata[instance].unschedulable += uint64(size)
	}

	return nil
}

// Score is calculated each time a new job is scheduled
func (p *PriorityBasedScheduler) addModelScore(priority requests.PriorityClass, modelPath string) {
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
func (p *PriorityBasedScheduler) chooseBestGPU(requiredMemory int64) (gpu.Instance, error) {
	// Chooses the gpu with the least amount of memory that can run the model
	var leastFree uint64
	// Chooses the gpu with the least amount of used memory to remove existing model weights
	var leastUsed uint64
	// Separates models whose weights do not fit in the GPU from those which are not schedulabe in the current cycle
	var unschedulable bool
	freeMemMap := make(map[uint64]gpu.Instance)
	usedMemMap := make(map[uint64]gpu.Instance)
	leastFree = math.MaxUint64
	leastUsed = math.MaxUint64
	for instance := range p.gpuMetadata {
		freeMemory, err := instance.FreeMemory()
		if err != nil {
			slog.Warn("could not list free memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		usedMemory, err := instance.UsedMemory()
		if err != nil {
			slog.Warn("could not list used memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		totalMemory, err := instance.TotalMemory()
		// Reduce the memory allocated for other models running this cycle
		totalMemoryAfter := totalMemory - p.gpuMetadata[instance].unschedulable
		if err != nil {
			slog.Warn("could not list total memory for GPU", "uuid", instance.GetUUID(), "error", err)
		}
		if totalMemory < uint64(requiredMemory) {
			continue
		}
		if totalMemoryAfter < uint64(requiredMemory) {
			unschedulable = true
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
		if unschedulable {
			slog.Error("no GPUs can fit the model, as other higher priority models are running")
			return nil, ErrNoGPUsSchedulabe
		}
		slog.Error("no GPUs can fit the model")
		return nil, ErrNoGPUsFit
	}
	if leastFree == math.MaxUint64 {
		return usedMemMap[leastUsed], ErrNoFreeGPUs
	}
	return freeMemMap[leastFree], nil
}

// Returns the string of modelPaths to be removed or an error if occured based on the memory to be freed.
// Parameters:
//   - instance: It is the GPU instance where the remove models action takes place
//   - requiredMemory: Amount of memory to clear up from the GPU
//   - toNotRemove: Hashset of models to not remove
func (p *PriorityBasedScheduler) removeModels(instance gpu.Instance, requiredMemory int64, toNotRemove map[string]struct{}) error {
	var priorities modelPriorityQueue

	gpuModels := p.gpuMetadata[instance].models
	for _, model := range gpuModels {
		score := p.modelScore[model]
		mp := newModelPriority(model, score)
		priorities = append(priorities, mp)
	}
	heap.Init(&priorities)

	for priorities.Len() > 0 {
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
		if _, ok := toNotRemove[mp.model]; ok {
			continue
		}
		p.stopModelsRunningJobs(mp.model)
		if err = p.engine.StopModel(mp.model); err != nil {
			return err
		}
		delete(p.modelToGPU, mp.model)
		// remove the stopped model from gpuMetadata
		for i, model := range gpuModels {
			if model == mp.model {
				gpuModels = append(gpuModels[:i], gpuModels[i+1:]...)
				break
			}
		}
		p.gpuMetadata[instance].models = gpuModels
	}

	return nil
}

func (p *PriorityBasedScheduler) runJobs() {
	models := p.engine.GetAllModels()
	firstJobs := make(chan struct{}, p.concurrency)
	pq := make(jobPriorityQueue, 0)
	for _, model := range models {
		for job := range p.pendingJobs[model] {
			pq = append(pq, job)
		}
	}
	heap.Init(&pq)

	for {
		select {
		case <-p.stopRunningNewJobs:
			return
		default:
		}
		if pq.Len() > 0 {
			job := pq.Pop().(*workload.InferenceJob)
			select {
			case firstJobs <- struct{}{}:
				go p.runJob(job)
			case <-p.doneJobs:
				go p.runJob(job)
			case <-p.stopRunningNewJobs:
				return
			}
		}

	}
}

func (p *PriorityBasedScheduler) runJob(job *workload.InferenceJob) {
	modelPath := job.GetRequest().EngineOpts.GetModelPath()
	delete(p.pendingJobs[modelPath], job)
	job.SetState(workload.RUNNING)
	job.TotalWaitTime += time.Since(job.QueuedAt)
	job.ClassWaitTime += time.Since(job.QueuedAt)
	job.StartedAt = time.Now()
	if !p.doesRunningJobsModelEntryExist(modelPath) {
		p.runningJobs[modelPath] = make(map[*workload.InferenceJob]struct{})
	}
	p.runningJobs[modelPath][job] = struct{}{}
	res, err := p.client.Serve(job.Ctx, job.GetRequest().ClientOpts, modelPath)
	defer func() {
		delete(p.runningJobs[modelPath], job)
		p.modelScore[modelPath] -= int(job.Priority)
		p.doneJobs <- job
	}()
	if err != nil {
		job.SetState(workload.FAILED)
		slog.Error("job failed to run", "error", err)
		return
	}
	fmt.Println(res)
	job.TotalRunTime += time.Since(job.StartedAt)
	job.ClassRunTime += time.Since(job.StartedAt)
	job.TotalTime = time.Since(job.CreatedAt)
	job.SetState(workload.COMPLETED)
	job.Cancel()
}

func (p *PriorityBasedScheduler) stopModelsRunningJobs(modelPath string) {
	for job := range p.runningJobs[modelPath] {
		if err := p.client.Stop(job); err != nil {
			slog.Error("failed to stop job", "error", err)
			return
		}
		delete(p.runningJobs[modelPath], job)
		job.RenewContext()
		job.QueuedAt = time.Now()
		job.TotalRunTime += time.Since(job.StartedAt)
		job.ClassRunTime += time.Since(job.StartedAt)
		job.SetState(workload.STOPPED)
		p.pendingJobs[modelPath][job] = struct{}{}
	}
}

func (p *PriorityBasedScheduler) updatePriority(job *workload.InferenceJob) {
	// add time.Since to job.ClassWaitTime as ClassWaitTime is only updated each time the job runs
	// time.Since(job.QueuedAt) covers the delta which is not convered since the last run
	priorityAging := p.normalizedPriorityFactor(job.ClassWaitTime+time.Since(job.QueuedAt), AGING)
	priorityDecay := p.normalizedPriorityFactor(job.ClassRunTime, DECAY)

	newPriority := int(math.Round(float64(job.BasePriority) + priorityAging - priorityDecay))
	p.modelScore[job.GetRequest().EngineOpts.GetModelPath()] += newPriority - int(job.Priority)
	job.Priority = requests.PriorityClass(min(max(0, newPriority), int(requests.PriorityCount)-1))
}

// normalizedPriorityFactor returns a values in the range [0, 1] for dynamic priority updates
func (p *PriorityBasedScheduler) normalizedPriorityFactor(duration time.Duration, kind priorityUpdateKind) float64 {
	if kind == AGING {
		return min(1, p.priorityAging*(float64(duration)/float64(p.maxWaitingTime)))
	}
	return min(1, p.priorityDecay*(float64(duration)/float64(p.maxRunningTime)))
}

func (p *PriorityBasedScheduler) populateGPUMetadata() error {
	instances, err := p.controller.GetInstances()
	if err != nil {
		return err
	}

	for _, instance := range instances {
		p.gpuMetadata[instance] = &GPUInfo{
			models: make([]string, 0),
		}
	}

	for model, instance := range p.modelToGPU {
		p.gpuMetadata[instance].models = append(p.gpuMetadata[instance].models, model)
	}

	return nil
}

func (p *PriorityBasedScheduler) doesPendingJobsModelEntryExist(modelPath string) bool {
	_, ok := p.pendingJobs[modelPath]
	return ok
}

func (p *PriorityBasedScheduler) doesRunningJobsModelEntryExist(modelPath string) bool {
	_, ok := p.runningJobs[modelPath]
	return ok
}
