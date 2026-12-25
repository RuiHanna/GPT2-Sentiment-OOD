'''
This module contains the implementation of a base configuration class (`PretrainedConfig`)
and a specific configuration classes (`GPT2Config`) for managing the hyperparameters
and architecture details of our GPT-2 model.
'''

from typing import Union, Tuple, Dict, Any
from pathlib import Path
from types import SimpleNamespace
import os
import json
import math
import yaml
from utils import CONFIG_NAME, hf_bucket_url, cached_path, is_remote_url


GPT2_SIZES = ('small', 'medium', 'large', 'xl')
ROUTING_DEFAULTS = dict(routing_iterations=2, routing_num_capsules=8, routing_dim=64)
ADAPTATION_DEFAULTS = dict(freeze_pooling=False, lora_rank=8, lora_alpha=16.0, lora_dropout=0.0)
AUXILIARY_LOSS_DEFAULTS = dict(ordinal_weight=0.0, intensity_weight=0.0,
                               intensity_scores=None, intensity_hidden_size=128)
BIDIRECTIONAL_DEFAULTS = dict(enabled=False, num_layers=1, num_heads=8,
                              intermediate_size=1536, dropout=0.1)
AP_OOD_DEFAULTS = dict(enabled=False, output='ap-ood', aux_train=[], epochs=5,
                       batch_size=16, learning_rate=0.001, num_heads=32, num_queries=2,
                       beta=1.0, aux_weight=1.0, id_acceptance=0.95, threshold=None,
                       ambiguity_band=0.0, sentiment_min_margin=0.20,
                       decision_rule='band')


def validate_ap_ood(ood):
  if type(ood['enabled']) is not bool:
    raise ValueError('ap_ood.enabled must be a boolean')
  for key in ('epochs', 'batch_size', 'num_heads', 'num_queries'):
    if type(ood[key]) is not int or ood[key] < (2 if key == 'batch_size' else 1):
      raise ValueError(f'Invalid ap_ood.{key}: {ood[key]}')
  for key in ('learning_rate', 'beta', 'aux_weight', 'id_acceptance', 'threshold',
              'ambiguity_band', 'sentiment_min_margin'):
    value = ood[key]
    if key == 'threshold' and value is None:
      continue
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
      raise ValueError(f'ap_ood.{key} must be a finite nonnegative number')
  if ood['learning_rate'] == 0 or not 0 < ood['id_acceptance'] <= 1:
    raise ValueError('ap_ood requires learning_rate > 0 and 0 < id_acceptance <= 1')
  if not 0 < ood['sentiment_min_margin'] <= 1:
    raise ValueError('ap_ood.sentiment_min_margin must be in (0, 1]')
  if ood['decision_rule'] not in ('band', 'lower_ambiguity'):
    raise ValueError('ap_ood.decision_rule must be band or lower_ambiguity')
  if ood['decision_rule'] == 'lower_ambiguity' and (not ood['enabled'] or not ood['ambiguity_band']):
    raise ValueError('lower_ambiguity requires ap_ood.enabled and a positive ambiguity_band')
  if not isinstance(ood['aux_train'], list) or any(
      not isinstance(path, str) or not path.strip() for path in ood['aux_train']):
    raise ValueError('ap_ood.aux_train must be a list of file paths')
  if not isinstance(ood['output'], str) or not ood['output'].strip():
    raise ValueError('ap_ood.output must be a nonempty path')
  directory = Path(ood['output'])
  if directory.anchor or directory == Path('.') or '..' in directory.parts:
    raise ValueError('ap_ood.output must be a subdirectory of paths.output')


def load_self_supervised(settings):
  if settings is None:
    return None
  if not isinstance(settings, dict):
    raise ValueError('self_supervised must be a mapping')
  options = dict(epochs=1, batch_size=8, max_length=128, max_tokens=2000000,
                 learning_rate=2e-5, temperature=0.05)
  options.update(settings)
  method = options.get('method')
  if method not in ('dapt', 'contrastive'):
    raise ValueError('self_supervised.method must be dapt or contrastive')
  if not isinstance(options.get('corpus'), str) or not options['corpus'].strip():
    raise ValueError('self_supervised.corpus must be a path to a review text file')
  for key, minimum in (('epochs', 1), ('batch_size', 2 if method == 'contrastive' else 1),
                       ('max_length', 2), ('max_tokens', 2)):
    if type(options[key]) is not int or options[key] < minimum:
      raise ValueError(f'self_supervised.{key} must be an integer >= {minimum}')
  for key in ('learning_rate', 'temperature'):
    value = options[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
      raise ValueError(f'self_supervised.{key} must be finite and positive')
  return options


def validate_fine_tuning(args):
  if args.fine_tune_mode not in ('last-linear-layer', 'full-model', 'last-n-layers', 'lora'):
    raise ValueError(f"Unknown fine_tune_mode: {args.fine_tune_mode}")
  if args.fine_tune_mode == 'last-n-layers' and (
      type(args.trainable_last_n_layers) is not int or args.trainable_last_n_layers < 1):
    raise ValueError('model.trainable_last_n_layers must be a positive integer')
  for field in ('keep_frozen_dropout', 'freeze_pooling'):
    if type(getattr(args, field, False)) is not bool:
      raise ValueError(f'model.{field} must be a boolean')
  if type(args.lora_rank) is not int or args.lora_rank < 1:
    raise ValueError('model.lora_rank must be a positive integer')
  if (type(args.lora_alpha) not in (int, float) or not math.isfinite(args.lora_alpha)
      or args.lora_alpha <= 0):
    raise ValueError('model.lora_alpha must be finite and positive')
  if type(args.lora_dropout) not in (int, float) or not 0 <= args.lora_dropout < 1:
    raise ValueError('model.lora_dropout must be in [0, 1)')


def load_options(settings, name, defaults):
  options = settings.get(name, {})
  if not isinstance(options, dict) or options.keys() - defaults.keys():
    raise ValueError(f'Invalid {name} options, expected keys from {", ".join(defaults)}')
  return {**defaults, **options}


def validate_sentiment_extensions(args):
  auxiliary = args.auxiliary_losses
  for key in ('ordinal_weight', 'intensity_weight'):
    value = auxiliary[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
      raise ValueError(f'auxiliary_losses.{key} must be a finite nonnegative number')
  if (auxiliary['ordinal_weight'] or auxiliary['intensity_weight']) and (
      args.loss != 'ce' or args.num_labels != 5):
    raise ValueError('Auxiliary losses require five-class cross entropy')
  if type(auxiliary['intensity_hidden_size']) is not int or auxiliary['intensity_hidden_size'] < 1:
    raise ValueError('auxiliary_losses.intensity_hidden_size must be a positive integer')
  scores = auxiliary['intensity_scores']
  if auxiliary['intensity_weight'] and (not isinstance(scores, str) or not scores.strip()):
    raise ValueError('Set auxiliary_losses.intensity_scores for continuous supervision')

  encoder = args.bidirectional_encoder
  if type(encoder['enabled']) is not bool:
    raise ValueError('bidirectional_encoder.enabled must be a boolean')
  for key in ('num_layers', 'num_heads', 'intermediate_size'):
    if type(encoder[key]) is not int or encoder[key] < 1:
      raise ValueError(f'bidirectional_encoder.{key} must be a positive integer')
  if type(encoder['dropout']) not in (int, float) or not 0 <= encoder['dropout'] < 1:
    raise ValueError('bidirectional_encoder.dropout must be in [0, 1)')


def load_experiment(path=None):
  """Read the SST experiment settings into the starter code's argument namespace."""
  if path is None:
    path = Path(__file__).parent / 'configs' / 'experiment.yaml'
  with open(path, encoding='utf-8') as stream:
    settings = yaml.safe_load(stream)
  paths = settings['paths'].copy()
  pretrained_by_size = paths.pop('pretrained_by_size', None)
  model = {**ROUTING_DEFAULTS, **ADAPTATION_DEFAULTS, 'trainable_last_n_layers': 4, **settings['model']}
  size = model.pop('size', 'small')
  if size not in GPT2_SIZES:
    raise ValueError(f"Unknown GPT-2 size: {size}. Choose from {', '.join(GPT2_SIZES)}")
  if pretrained_by_size is not None:
    paths['pretrained'] = pretrained_by_size.get(size)
  if not isinstance(paths.get('pretrained'), str) or not paths['pretrained'].strip():
    raise ValueError(f'No local pretrained directory configured for GPT-2 {size}')
  training = {'scheduler': 'none', 'warmup_ratio': 0.0, 'eval_every_updates': 0,
              'init_from': None, 'word_shuffle_prob': 0.0, 'word_shuffle_span': 4,
              'log_iteration_metrics': False,
              'checkpoint_every_iterations': 0,
              'iteration_metrics_at_checkpoints_only': False,
              **settings['training']}
  args = SimpleNamespace(**paths, **model, **training, model_size=size)
  args.ap_ood = {**AP_OOD_DEFAULTS, **settings.get('ap_ood', {})}
  args.self_supervised = load_self_supervised(settings.get('self_supervised'))
  args.auxiliary_losses = load_options(settings, 'auxiliary_losses', AUXILIARY_LOSS_DEFAULTS)
  args.bidirectional_encoder = load_options(settings, 'bidirectional_encoder', BIDIRECTIONAL_DEFAULTS)
  validate_sentiment_extensions(args)
  validate_ap_ood(args.ap_ood)
  if args.pooling not in ('last_token', 'attention', 'heinsen'):
    raise ValueError(f"Unknown pooling mode: {args.pooling}")
  if args.pooling == 'heinsen':
    for key in ROUTING_DEFAULTS:
      if type(getattr(args, key)) is not int or getattr(args, key) < 1:
        raise ValueError(f'model.{key} must be a positive integer')
  if args.classifier not in ('linear', 'mlp'):
    raise ValueError(f"Unknown classifier: {args.classifier}")
  if args.classifier == 'mlp':
    width = getattr(args, 'mlp_hidden_size', None)
    if type(width) is not int or width < 1:
      raise ValueError("model.mlp_hidden_size must be a positive integer for the MLP head")
  if args.loss not in ('ce', 'coral'):
    raise ValueError(f"Unknown loss: {args.loss}")
  if args.ap_ood['enabled'] and args.ap_ood['ambiguity_band'] and args.loss != 'ce':
    raise ValueError('ap_ood.ambiguity_band requires a cross-entropy sentiment classifier')
  if type(args.use_rdrop) is not bool:
    raise ValueError("model.use_rdrop must be a boolean")
  if (type(args.rdrop_alpha) not in (int, float) or not math.isfinite(args.rdrop_alpha)
      or args.rdrop_alpha < 0):
    raise ValueError("model.rdrop_alpha must be a finite nonnegative number")
  validate_fine_tuning(args)
  if type(args.seed) is not int or not 0 <= args.seed < 2**32:
    raise ValueError('training.seed must be an integer in [0, 2**32)')
  if min(args.batch_size, args.eval_batch_size, args.gradient_accumulation_steps, args.epochs, args.max_length) < 1:
    raise ValueError("Batch size, accumulation steps, epochs and max_length must be positive")
  if type(args.eval_every_updates) is not int or args.eval_every_updates < 0:
    raise ValueError("training.eval_every_updates must be a nonnegative integer")
  if type(args.log_iteration_metrics) is not bool:
    raise ValueError("training.log_iteration_metrics must be a boolean")
  if type(args.checkpoint_every_iterations) is not int or args.checkpoint_every_iterations < 0:
    raise ValueError("training.checkpoint_every_iterations must be a nonnegative integer")
  if type(args.iteration_metrics_at_checkpoints_only) is not bool:
    raise ValueError("training.iteration_metrics_at_checkpoints_only must be a boolean")
  if args.iteration_metrics_at_checkpoints_only and not args.checkpoint_every_iterations:
    raise ValueError("Checkpoint-only iteration metrics require training.checkpoint_every_iterations")
  if args.init_from is not None and (not isinstance(args.init_from, str) or not args.init_from.strip()):
    raise ValueError("training.init_from must be a checkpoint path or null")
  if type(args.word_shuffle_prob) not in (int, float) or not 0 <= args.word_shuffle_prob <= 1:
    raise ValueError("training.word_shuffle_prob must be a number in [0, 1]")
  if type(args.word_shuffle_span) is not int or args.word_shuffle_span < 2:
    raise ValueError("training.word_shuffle_span must be an integer >= 2")
  if args.scheduler not in ('none', 'linear', 'cosine'):
    raise ValueError('training.scheduler must be none, linear or cosine')
  if type(args.warmup_ratio) not in (int, float) or not 0 <= args.warmup_ratio < 1:
    raise ValueError('training.warmup_ratio must be a number in [0, 1)')
  return args


class PretrainedConfig(object):
  model_type: str = ""
  is_composition: bool = False

  def __init__(self, **kwargs):
    # Attributes with defaults
    self.return_dict = kwargs.pop("return_dict", True)
    self.output_hidden_states = kwargs.pop("output_hidden_states", False)
    self.output_attentions = kwargs.pop("output_attentions", False)
    self.torchscript = kwargs.pop("torchscript", False)  # Only used by PyTorch models
    self.use_bfloat16 = kwargs.pop("use_bfloat16", False)
    self.pruned_heads = kwargs.pop("pruned_heads", {})
    self.tie_word_embeddings = kwargs.pop(
      "tie_word_embeddings", True
    )  # Whether input and output word embeddings should be tied for all MLM, LM and Seq2Seq models.

    # Is decoder is used in encoder-decoder models to differentiate encoder from decoder
    self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
    self.is_decoder = kwargs.pop("is_decoder", False)
    self.add_cross_attention = kwargs.pop("add_cross_attention", False)
    self.tie_encoder_decoder = kwargs.pop("tie_encoder_decoder", False)

    # Parameters for sequence generation
    self.max_length = kwargs.pop("max_length", 20)
    self.min_length = kwargs.pop("min_length", 0)
    self.do_sample = kwargs.pop("do_sample", False)
    self.early_stopping = kwargs.pop("early_stopping", False)
    self.num_beams = kwargs.pop("num_beams", 1)
    self.num_beam_groups = kwargs.pop("num_beam_groups", 1)
    self.diversity_penalty = kwargs.pop("diversity_penalty", 0.0)
    self.temperature = kwargs.pop("temperature", 1.0)
    self.top_k = kwargs.pop("top_k", 50)
    self.top_p = kwargs.pop("top_p", 1.0)
    self.repetition_penalty = kwargs.pop("repetition_penalty", 1.0)
    self.length_penalty = kwargs.pop("length_penalty", 1.0)
    self.no_repeat_ngram_size = kwargs.pop("no_repeat_ngram_size", 0)
    self.encoder_no_repeat_ngram_size = kwargs.pop("encoder_no_repeat_ngram_size", 0)
    self.bad_words_ids = kwargs.pop("bad_words_ids", None)
    self.num_return_sequences = kwargs.pop("num_return_sequences", 1)
    self.chunk_size_feed_forward = kwargs.pop("chunk_size_feed_forward", 0)
    self.output_scores = kwargs.pop("output_scores", False)
    self.return_dict_in_generate = kwargs.pop("return_dict_in_generate", False)
    self.forced_bos_token_id = kwargs.pop("forced_bos_token_id", None)
    self.forced_eos_token_id = kwargs.pop("forced_eos_token_id", None)

    # Fine-tuning task arguments
    self.architectures = kwargs.pop("architectures", None)
    self.finetuning_task = kwargs.pop("finetuning_task", None)
    self.id2label = kwargs.pop("id2label", None)
    self.label2id = kwargs.pop("label2id", None)
    if self.id2label is not None:
      kwargs.pop("num_labels", None)
      self.id2label = dict((int(key), value) for key, value in self.id2label.items())
      # Keys are always strings in JSON so convert ids to int here.
    else:
      self.num_labels = kwargs.pop("num_labels", 2)

    # Tokenizer arguments
    self.tokenizer_class = kwargs.pop("tokenizer_class", None)
    self.prefix = kwargs.pop("prefix", None)
    self.bos_token_id = kwargs.pop("bos_token_id", None)
    self.pad_token_id = kwargs.pop("pad_token_id", None)
    self.eos_token_id = kwargs.pop("eos_token_id", None)
    self.sep_token_id = kwargs.pop("sep_token_id", None)

    self.decoder_start_token_id = kwargs.pop("decoder_start_token_id", None)

    # task specific arguments
    self.task_specific_params = kwargs.pop("task_specific_params", None)

    # TPU arguments
    self.xla_device = kwargs.pop("xla_device", None)

    # Name or path to the pretrained checkpoint
    self.name_or_path = str(kwargs.pop("name_or_path", ""))

    # Drop the transformers version info
    kwargs.pop("transformers_version", None)

    # Additional attributes without default values
    for key, value in kwargs.items():
      try:
        setattr(self, key, value)
      except AttributeError as err:
        raise err

  @classmethod
  def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs) -> "PretrainedConfig":
    config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
    return cls.from_dict(config_dict, **kwargs)

  @classmethod
  def _dict_from_json_file(cls, json_file: Union[str, os.PathLike]):
    with open(json_file, "r", encoding="utf-8") as reader:
      text = reader.read()
    return json.loads(text)

  @classmethod
  def from_dict(cls, config_dict: Dict[str, Any], **kwargs) -> "PretrainedConfig":
    return_unused_kwargs = kwargs.pop("return_unused_kwargs", False)

    config = cls(**config_dict)

    if hasattr(config, "pruned_heads"):
      config.pruned_heads = dict((int(key), value) for key, value in config.pruned_heads.items())

    # Update config with kwargs if needed
    to_remove = []
    for key, value in kwargs.items():
      if hasattr(config, key):
        setattr(config, key, value)
        to_remove.append(key)
    for key in to_remove:
      kwargs.pop(key, None)

    if return_unused_kwargs:
      return config, kwargs
    else:
      return config

  @classmethod
  def get_config_dict(
          cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs
  ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_dir = kwargs.pop("cache_dir", None)
    force_download = kwargs.pop("force_download", False)
    resume_download = kwargs.pop("resume_download", False)
    proxies = kwargs.pop("proxies", None)
    use_auth_token = kwargs.pop("use_auth_token", None)
    local_files_only = kwargs.pop("local_files_only", False)
    revision = kwargs.pop("revision", None)

    pretrained_model_name_or_path = str(pretrained_model_name_or_path)
    if os.path.isdir(pretrained_model_name_or_path):
      config_file = os.path.join(pretrained_model_name_or_path, CONFIG_NAME)
    elif os.path.isfile(pretrained_model_name_or_path) or is_remote_url(pretrained_model_name_or_path):
      config_file = pretrained_model_name_or_path
    else:
      config_file = hf_bucket_url(
        pretrained_model_name_or_path, filename=CONFIG_NAME, revision=revision, mirror=None
      )

    try:
      # Load from URL or cache if already cached
      resolved_config_file = cached_path(
        config_file,
        cache_dir=cache_dir,
        force_download=force_download,
        proxies=proxies,
        resume_download=resume_download,
        local_files_only=local_files_only,
        use_auth_token=use_auth_token,
      )
      # Load config dict
      config_dict = cls._dict_from_json_file(resolved_config_file)

    except EnvironmentError as err:
      msg = (
        f"Can't load config for '{pretrained_model_name_or_path}'. Make sure that:\n\n"
        f"- '{pretrained_model_name_or_path}' is a correct model identifier listed on 'https://huggingface.co/models'\n\n"
        f"- or '{pretrained_model_name_or_path}' is the correct path to a directory containing a {CONFIG_NAME} file\n\n"
      )
      raise EnvironmentError(msg)

    except json.JSONDecodeError:
      msg = (
        "Couldn't reach server at '{}' to download configuration file or "
        "configuration file is not a valid JSON file. "
        "Please check network or file content here: {}.".format(config_file, resolved_config_file)
      )
      raise EnvironmentError(msg)

    return config_dict, kwargs


class GPT2Config(PretrainedConfig):
  model_type = "gpt"

  def __init__(
          self,
          vocab_size=50257,
          hidden_size=768,
          num_hidden_layers=12,
          num_attention_heads=12,
          intermediate_size=3072,
          hidden_act="gelu",
          hidden_dropout_prob=0.1,
          attention_probs_dropout_prob=0.1,
          max_position_embeddings=1024,
          type_vocab_size=2,
          initializer_range=0.02,
          layer_norm_eps=1e-5,
          pad_token_id=0,
          gradient_checkpointing=False,
          position_embedding_type="learnable",
          use_cache=True,
          **kwargs
  ):
    super().__init__(pad_token_id=pad_token_id, **kwargs)

    self.vocab_size = vocab_size
    self.hidden_size = hidden_size
    self.num_hidden_layers = num_hidden_layers
    self.num_attention_heads = num_attention_heads
    self.hidden_act = hidden_act
    self.intermediate_size = intermediate_size
    self.hidden_dropout_prob = hidden_dropout_prob
    self.attention_probs_dropout_prob = attention_probs_dropout_prob
    self.max_position_embeddings = max_position_embeddings
    self.type_vocab_size = type_vocab_size
    self.initializer_range = initializer_range
    self.layer_norm_eps = layer_norm_eps
    self.gradient_checkpointing = gradient_checkpointing
    self.position_embedding_type = position_embedding_type
    self.use_cache = use_cache



