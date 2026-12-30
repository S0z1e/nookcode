package rpc

import "errors"

const setEffortRequiresEffortMessage = `set_effort requires effort (low|medium|high, or "" for model default)`

type setEffortResponse struct {
	Effort             string `json:"effort"`
	SessionEffort      string `json:"session_effort"`
	ModelDefaultEffort string `json:"model_default_effort"`
}

// setEffort runs on the reader goroutine so a running turn observes the new
// value on its next LLM request rather than after the current turn drains.
func (s *Server) setEffort(req Request) {
	if req.Effort == nil {
		s.respond(req, nil, errors.New(setEffortRequiresEffortMessage))
		return
	}
	if _, err := s.app.SetSessionEffort(*req.Effort); err != nil {
		s.respond(req, nil, err)
		return
	}
	effort, sessionEffort, modelDefaultEffort := s.app.EffortState()
	s.mu.Lock()
	s.state.effort = effort
	s.state.sessionEffort = sessionEffort
	s.state.modelDefaultEffort = modelDefaultEffort
	s.mu.Unlock()
	s.respond(req, setEffortResponse{
		Effort:             effort,
		SessionEffort:      sessionEffort,
		ModelDefaultEffort: modelDefaultEffort,
	}, nil)
}
