package workload

import (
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
	state    State
	id       string
	priority requests.PriorityClass
	request  requests.InferenceRequest
}

// TODO: Add priority to the constructor
func NewInferenceJob(request requests.InferenceRequest) *InferenceJob {
	return &InferenceJob{
		state:   PENDING,
		request: request,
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
	return i.priority
}

func (i *InferenceJob) SetPriority(priority requests.PriorityClass) {
	i.priority = priority
}
