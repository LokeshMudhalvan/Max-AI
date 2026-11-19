package workload

import (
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
	state       State
	pid         string
	memoryUsage int
	uptime      time.Duration
	priority    requests.PriorityClass
	request     requests.InferenceRequest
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
