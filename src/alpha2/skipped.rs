// Appended to coevol166 in the alpha.2 staging directory.
impl ServerProdRuntime174 {
    pub(crate) fn proof_only_outcome(
        &self,
        lane: &str,
        chosen_idx: usize,
        require: Option<bool>,
        kind: Option<&str>,
    ) -> Result<ServerSearchOutcome174, (&'static str, String)> {
        let loaded = self.gpu_by_lane.get(lane);
        if loaded.is_none()
            && (require.unwrap_or(self.require_evaluator)
                || matches!(kind, Some("gpu" | "nn" | "rapfi")))
        {
            return Err((
                "evaluator_not_loaded",
                format!("production evaluator required for lane='{lane}', but none loaded"),
            ));
        }
        // A certificate bypasses search. No query sequence advance, no observer
        // mutation, no invented visits, no scalar root estimate, no GPU block.
        let stats = SearchRunStats166 {
            chosen_idx,
            total_wall_ns: 0,
            prefetch0_ns: 0,
            block0_ns: 0,
            mandatory_block0_overrun: false,
            deadline_miss: false,
            observer_ns: 0,
            blocks: 0,
            sims_total: 0,
            focus_blocks: 0,
            gpu_blocks: 0,
            optional_skipped: 0,
            late_dropped: 0,
            early_stopped: true,
            conformal_fallback: false,
            visit_probs: Vec::new(),
            action_qs: Vec::new(),
            visited_action_qs: Vec::new(),
            pre_search_eval_value: None,
            root_value: None,
        };
        Ok(ServerSearchOutcome174 {
            chosen_idx,
            stats,
            search_path: "gq4::root_certificate",
            controller_mode: ControllerMode166::QuartzProd.name(),
            evaluator_loaded: loaded.is_some(),
            evaluator_kind: if loaded.is_some() {
                "gpu_socket_batched"
            } else {
                "none_seeded_rollout"
            }
            .to_string(),
            evaluator_sha256: loaded.and_then(|(_, _, sha)| sha.clone()),
            weights_digest: loaded.map_or(0, |(_, gpu, _)| gpu.weights_digest),
            observer_kind: self.obs_model.kind.name(),
            observer_sha256: self.obs_sha256.clone(),
            fpu_reduction: 0.0,
        })
    }
}
