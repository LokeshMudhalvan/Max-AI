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
	id            string
	state         State
	TotalRunTime  time.Duration
	TotalWaitTime time.Duration
	// ClassRunTime is reset each time the Priority Class changes
	ClassRunTime time.Duration
	// ClassWaitTime is reset each time the Priority Class changes
	ClassWaitTime time.Duration
	TotalTime     time.Duration
	QueuedAt      time.Time
	StartedAt     time.Time
	CreatedAt     time.Time
	Ctx           context.Context
	Cancel        context.CancelFunc
	// BasePriority is the priority initially entered by user
	BasePriority requests.PriorityClass
	// Priority is dynamically updated by the scheduler
	Priority requests.PriorityClass
	request  requests.InferenceRequest
}

// TODO: Add priority to the constructor
func NewInferenceJob(request requests.InferenceRequest, ctx context.Context, cancel context.CancelFunc) *InferenceJob {
	return &InferenceJob{
		state:     PENDING,
		request:   request,
		Ctx:       ctx,
		Cancel:    cancel,
		CreatedAt: time.Now(),
		QueuedAt:  time.Now(),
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
