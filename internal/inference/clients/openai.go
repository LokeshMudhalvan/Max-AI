package clients

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"time"

	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

var (
	openAIClient       *OpenAIClient
	openAIOnce         sync.Once
	ErrBaseURLRequired = errors.New("base url is a required field")
	ErrPromptRequired  = errors.New("prompt is a required field")
)

type OpenAIClient struct {
	client openai.Client
}

type OpenAIClientCreator struct{}

type OpenAIClientOpts struct {
	// Prompt to send the model
	Prompt string
	// Base URL of the model
	BaseURL string
	// Optional: API key for the model
	APIKey string
	// Optional: Temperature for the response
	Temperature float64
	// Optional: Response wait timeout, defaults to 5 minutes
	ResponeTimeout time.Duration
	// Optional: Timeout for the model to be ready, defaults to 10 seconds
	ModelReadyTimeout time.Duration
}

func (oo *OpenAIClientOpts) ValidateClientOpts() error {
	if oo.BaseURL == "" {
		return ErrBaseURLRequired
	}
	if oo.Prompt == "" {
		return ErrPromptRequired
	}
	if oo.ResponeTimeout == 0 {
		oo.ResponeTimeout = 5 * time.Minute
	}
	if oo.ModelReadyTimeout == 0 {
		oo.ModelReadyTimeout = 10 * time.Second
	}
	return nil
}

func (oo *OpenAIClientOpts) GenerateParams() openai.ChatCompletionNewParams {
	return openai.ChatCompletionNewParams{
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(oo.Prompt),
		},
		Temperature: openai.Float(oo.Temperature),
	}
}

func (oo *OpenAIClientOpts) GenerateOpts() []option.RequestOption {
	var options []option.RequestOption
	options = append(options, option.WithBaseURL(oo.BaseURL))

	if oo.APIKey != "" {
		options = append(options, option.WithAPIKey(oo.APIKey))
	}

	return options
}

func (oc OpenAIClientCreator) CreateClient() inference.Client {
	return newOpenAIClient()
}

func newOpenAIClient() *OpenAIClient {
	openAIOnce.Do(func() {
		openAIClient = &OpenAIClient{
			client: openai.NewClient(),
		}
	})
	return openAIClient
}

func (o *OpenAIClient) Serve(ctx context.Context, opts requests.ClientOpts, model string) (string, error) {
	clientOpts := opts.(*OpenAIClientOpts)
	if err := clientOpts.ValidateClientOpts(); err != nil {
		return "", err
	}
	params := clientOpts.GenerateParams()
	options := clientOpts.GenerateOpts()
	modelCtx, modelCancel := context.WithTimeout(ctx, clientOpts.ModelReadyTimeout)
	defer modelCancel()
	if err := o.waitForModel(modelCtx, options, model); err != nil {
		return "", err
	}
	chatCtx, chatCancel := context.WithTimeout(ctx, clientOpts.ResponeTimeout)
	defer chatCancel()
	resp, err := o.client.Chat.Completions.New(chatCtx, params, options...)
	if err != nil {
		return "", err
	}

	return resp.Choices[0].Message.Content, nil
}

func (o *OpenAIClient) Stop(job *workload.InferenceJob) error {
	job.Cancel()
	return nil
}

func (o *OpenAIClient) waitForModel(ctx context.Context, opts []option.RequestOption, model string) error {
	minWait := 500 * time.Millisecond
	n := 0
	wait := 0 * time.Millisecond
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}

		slog.Info("Listing all models")
		models, err := o.client.Models.List(ctx, opts...)
		if err == nil {
			for _, m := range models.Data {
				if m.ID == model {
					return nil
				}
			}
		}
		wait = minWait * (1 << n)
		n += 1
		slog.Info("Model not found. Retrying", "model", model)
	}
}
