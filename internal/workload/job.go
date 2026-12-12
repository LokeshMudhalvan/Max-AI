package workload

import (
	"context"
	"time"

	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
)

type State int

const (
	RUNNING State = iota
	STOPPED
	PENDING
	COMPLETED
	FAILED
)

// Represents a single inferenceJob
type InferenceJob struct {
	state     State
	id        string
	runTime   time.Duration
	waitTime  time.Duration
	totalTime time.Duration
	Ctx       context.Context
	Cancel    context.CancelFunc
	Priority  requests.PriorityClass
	request   requests.InferenceRequest
}

// TODO: Add priority to the constructor
func NewInferenceJob(request requests.InferenceRequest, ctx context.Context, cancel context.CancelFunc) *InferenceJob {
	return &InferenceJob{
		state:   PENDING,
		request: request,
		Ctx:     ctx,
		Cancel:  cancel,
	}
}

func (i *InferenceJob) GetState() State {
	return i.state
}

func (i *InferenceJob) SetState(state State) {
	i.state = state
}

func (i *InferenceJob) GetRequest() requests.InferenceRequest {
	return i.request
}

func (i *InferenceJob) GetPriority() requests.PriorityClass {
	return i.Priority
}

func (i *InferenceJob) SetPriority(priority requests.PriorityClass) {
	i.Priority = priority
}
