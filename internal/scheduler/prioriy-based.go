package scheduler

import (
	"github.com/lokeshMudhalvan/Max-AI/internal/gpu"
	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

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
	p.controller.GetInstances()
	return nil
}

func (p *PriorityBasedScheduler) Preempt() {
}

// approximately calculates the VRAM required to run the model required for the inference job
func (p *PriorityBasedScheduler) vramRequired() {
}
