import copy
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from lm_eval.utils import handle_non_serializable


logger = logging.getLogger(__name__)


def _json_ready(payload: Any) -> Any:
    """Return a JSON-serializable copy of payload."""
    if payload is None:
        return None
    return json.loads(
        json.dumps(payload, default=handle_non_serializable, ensure_ascii=False)
    )


def _to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _split_tags(tags_value: Any) -> List[str]:
    if tags_value is None:
        return []
    if isinstance(tags_value, (list, tuple)):
        return [str(tag).strip() for tag in tags_value if str(tag).strip()]
    return [tag.strip() for tag in str(tags_value).split("|") if tag.strip()]


class OpikLogger:
    """
    Logs evaluation runs and optional per-sample traces/datasets to Comet Opik.
    """

    _CLIENT_KWARGS = {"project_name", "workspace", "host", "api_key"}

    def __init__(
        self,
        init_args: Optional[Dict[str, Any]] = None,
        metadata_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        init_args = copy.deepcopy(init_args or {})
        metadata_args = copy.deepcopy(metadata_args or {})

        try:
            import opik
            from opik.api_objects import opik_client
            from opik.api_objects.experiment import experiment_item
        except Exception as exc:  # pragma: no cover - import guarded for runtime usage
            raise RuntimeError(
                "Opik logger requires the `opik` extra. Install with `pip install lm_eval[opik]`."
            ) from exc

        self._opik_mod = opik
        self._experiment_item_cls = experiment_item.ExperimentItemReferences

        client_kwargs = {
            key: init_args.pop(key)
            for key in list(init_args.keys())
            if key in self._CLIENT_KWARGS
        }

        if client_kwargs:
            self.client = self._opik_mod.Opik(**client_kwargs)
        else:
            self.client = self._opik_mod.Opik()

        self.metadata = _json_ready(metadata_args) or {}
        self.logging_options = init_args

        self.run_id = self.logging_options.pop("run_id", None) or datetime.utcnow().strftime(
            "%Y%m%d-%H%M%S"
        )
        self.base_tags = _split_tags(self.logging_options.pop("tags", None))
        self.log_sample_traces = _to_bool(
            self.logging_options.pop("log_sample_traces", True), default=True
        )
        self.log_sample_dataset = _to_bool(
            self.logging_options.pop("log_sample_dataset", True), default=True
        )

        self.dataset_description = self.logging_options.pop(
            "dataset_description", None
        )
        self.dataset_name_template = self.logging_options.pop("dataset_name", None)
        self.dataset_prefix = self.logging_options.pop("dataset_prefix", None)

        self.experiment_name_template = self.logging_options.pop("experiment_name", None)
        self.experiment_prefix = self.logging_options.pop("experiment_prefix", None)

        self.trace_name_template = self.logging_options.pop("trace_name", None)

        self.results: Dict[str, Any] = {}
        self.task_configs: Dict[str, Any] = {}
        self.cli_config: Dict[str, Any] = {}
        self.task_names: List[str] = []
        self.summary_trace = None

        self._datasets: Dict[str, Any] = {}
        self._experiments: Dict[str, Any] = {}

    def _format_template(self, template: Optional[str], **values: Any) -> Optional[str]:
        if template is None:
            return None
        try:
            return template.format(**values)
        except Exception:
            logger.debug(
                "Failed to format template '%s' with context %s", template, values
            )
            return template

    def post_init(self, results: Dict[str, Any]) -> None:
        self.results = copy.deepcopy(results)
        self.task_names = list(self.results.get("results", {}).keys())
        self.task_configs = copy.deepcopy(self.results.get("configs", {}))
        self.cli_config = copy.deepcopy(self.results.get("config", {}))

    def _serialize(self, payload: Any) -> Any:
        return _json_ready(payload)

    def _summary_trace_name(self) -> str:
        default_name = f"lm-eval/{self.cli_config.get('model', 'unknown')}:{self.run_id}"
        return self._format_template(
            self.trace_name_template or default_name,
            run_id=self.run_id,
            model=self.cli_config.get("model"),
        )

    def log_eval_result(self) -> None:
        if not self.results:
            return

        input_payload = {
            "model": self.cli_config.get("model"),
            "model_args": self.cli_config.get("model_args"),
            "tasks": self.task_names,
        }

        output_payload = {
            "results": self.results.get("results"),
            "groups": self.results.get("groups"),
            "n-shot": self.results.get("n-shot"),
            "n-samples": self.results.get("n-samples"),
        }

        metadata_payload = {
            "lm_eval_config": self.cli_config,
            "versions": self.results.get("versions"),
            "higher_is_better": self.results.get("higher_is_better"),
            "group_subtasks": self.results.get("group_subtasks"),
        }

        if self.metadata:
            metadata_payload["metadata"] = self.metadata

        self.summary_trace = self.client.trace(
            name=self._summary_trace_name(),
            input=self._serialize(input_payload),
            output=self._serialize(output_payload),
            metadata=self._serialize(metadata_payload),
            tags=list(dict.fromkeys(self.base_tags + ["lm-eval", "summary"])),
        )

    def _dataset_name_for_task(self, task_name: str) -> str:
        template = self.dataset_name_template
        if template:
            return self._format_template(
                template,
                task=task_name,
                run_id=self.run_id,
                model=self.cli_config.get("model"),
            )
        if self.dataset_prefix:
            return f"{self.dataset_prefix}{task_name}"
        return task_name

    def _experiment_name_for_task(self, task_name: str) -> str:
        template = self.experiment_name_template
        default_name = f"{task_name}-{self.run_id}"
        if template:
            return self._format_template(
                template,
                task=task_name,
                run_id=self.run_id,
                model=self.cli_config.get("model"),
            )
        if self.experiment_prefix:
            return f"{self.experiment_prefix}{task_name}-{self.run_id}"
        return default_name

    def _ensure_dataset(self, dataset_name: str, description: Optional[str]):
        if dataset_name in self._datasets:
            return self._datasets[dataset_name]
        try:
            dataset_obj = self.client.get_dataset(dataset_name)
        except Exception:
            dataset_obj = self.client.get_or_create_dataset(
                dataset_name, description=description
            )
        self._datasets[dataset_name] = dataset_obj
        return dataset_obj

    def _create_experiment(self, dataset_name: str, experiment_name: str):
        key = (dataset_name, experiment_name)
        if key in self._experiments:
            return self._experiments[key]
        experiment_obj = self.client.create_experiment(
            dataset_name=dataset_name,
            name=experiment_name,
            experiment_config=self.metadata if self.metadata else None,
        )
        self._experiments[key] = experiment_obj
        return experiment_obj

    def _sample_trace_input(self, sample: Dict[str, Any], task_name: str) -> Dict[str, Any]:
        return {
            "doc": sample.get("doc"),
            "arguments": sample.get("arguments"),
            "filter": sample.get("filter"),
            "task": task_name,
        }

    def _sample_trace_output(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        metrics = {
            metric_name: sample.get(metric_name)
            for metric_name in sample.get("metrics", [])
            if metric_name in sample
        }
        return {
            "target": sample.get("target"),
            "resps": sample.get("resps"),
            "filtered_resps": sample.get("filtered_resps"),
            "metrics": metrics,
        }

    def _build_dataset_payload(
        self,
        sample: Dict[str, Any],
        task_name: str,
        dataset_item_id: str,
        trace_id: Optional[str],
    ) -> Dict[str, Any]:
        payload = {
            "id": dataset_item_id,
            "task": task_name,
            "doc_id": sample.get("doc_id"),
            "doc": sample.get("doc"),
            "target": sample.get("target"),
            "arguments": sample.get("arguments"),
            "resps": sample.get("resps"),
            "filtered_resps": sample.get("filtered_resps"),
            "metrics": {
                metric_name: sample.get(metric_name)
                for metric_name in sample.get("metrics", [])
                if metric_name in sample
            },
            "filter": sample.get("filter"),
            "run_id": self.run_id,
        }
        if trace_id is not None:
            payload["trace_id"] = trace_id
        if self.metadata:
            payload["metadata"] = self.metadata
        return self._serialize(payload)

    def log_eval_samples(self, samples: Dict[str, List[Dict[str, Any]]]) -> None:
        if not samples:
            return

        if not (self.log_sample_dataset or self.log_sample_traces):
            logger.info(
                "Opik sample logging disabled (log_sample_dataset/log_sample_traces are False)."
            )
            return

        for task_name, task_samples in samples.items():
            if not task_samples:
                continue

            dataset_name = self._dataset_name_for_task(task_name)
            dataset_description = (
                self.dataset_description
                or self.task_configs.get(task_name, {}).get("description")
            )

            dataset_obj = None
            if self.log_sample_dataset:
                dataset_obj = self._ensure_dataset(dataset_name, dataset_description)

            experiment_obj = None
            if self.log_sample_traces:
                experiment_obj = self._create_experiment(
                    dataset_name=dataset_name,
                    experiment_name=self._experiment_name_for_task(task_name),
                )

            dataset_items: List[Dict[str, Any]] = []
            experiment_links: List[Any] = []

            for idx, sample in enumerate(task_samples):
                dataset_item_id = f"{task_name}-{self.run_id}-{sample.get('doc_id')}-{idx}"
                trace_id = None

                if self.log_sample_traces:
                    trace = self.client.trace(
                        name=f"{task_name}#{sample.get('doc_id')}",
                        input=self._serialize(
                            self._sample_trace_input(sample, task_name)
                        ),
                        output=self._serialize(self._sample_trace_output(sample)),
                        metadata=self._serialize(
                            {"task": task_name, "run_id": self.run_id, **self.metadata}
                        ),
                        tags=list(
                            dict.fromkeys(self.base_tags + ["lm-eval", task_name])
                        ),
                    )
                    trace_id = trace.id
                    if experiment_obj is not None:
                        experiment_links.append(
                            self._experiment_item_cls(
                                dataset_item_id=dataset_item_id, trace_id=trace_id
                            )
                        )

                if self.log_sample_dataset and dataset_obj is not None:
                    dataset_items.append(
                        self._build_dataset_payload(
                            sample=sample,
                            task_name=task_name,
                            dataset_item_id=dataset_item_id,
                            trace_id=trace_id,
                        )
                    )

            if dataset_obj is not None and dataset_items:
                dataset_obj.insert(dataset_items)

            if experiment_obj is not None and experiment_links:
                experiment_obj.insert(experiment_links)

    def finish(self) -> None:
        try:
            self.client.flush()
        except Exception:
            logger.debug("Failed to flush Opik client", exc_info=True)
