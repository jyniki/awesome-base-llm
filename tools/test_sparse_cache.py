import unittest

from estimate import full_attention_share, kv_estimate, load_config
from estimate_mtp import estimate_one as estimate_mtp


class SparseCacheTests(unittest.TestCase):
    def test_minimax_block_budget_affects_reads_but_not_storage(self):
        config = load_config('minimax-m3.1-flash')
        before = kv_estimate({}, config)
        config['sparse_attention_config']['sparse_topk_blocks'] //= 2
        after = kv_estimate({}, config)
        self.assertEqual(before['kv_bytes_per_token'], after['kv_bytes_per_token'])
        self.assertEqual(before['selected_kv_bytes_128k'], 2 * after['selected_kv_bytes_128k'])
        self.assertEqual(before['selected_kv_bytes_128k'], 251658240)

    def test_official_mtp_count_overrides_dense_layer_approximation(self):
        model = {'slug': 'qwen4-35b-a3b', 'params': {'mtp_b': 2, 'mtp_method': 'official'}}
        self.assertEqual(estimate_mtp(model)['mtp_b'], 2)

    def test_draft_heads_are_not_ordinary_decoder_layers(self):
        for slug in ('deepseek-v4.1-flash-1214', 'mistral-large-4'):
            with self.subTest(slug=slug):
                result = estimate_mtp({'slug': slug})
                self.assertEqual(result['n_mtp_field'], 3)
                self.assertIsNone(result['mtp_b'])

    def test_deepseek_reindex_does_not_duplicate_global_cache(self):
        config = load_config('deepseek-v4.1-flash-1214')
        cache = kv_estimate({}, config)
        self.assertEqual(cache['kv_bytes_per_token'], 3240)
        config['index_source_layer_ids'] = config['kv_source_layer_ids']
        self.assertEqual(cache['kv_bytes_per_token'], kv_estimate({}, config)['kv_bytes_per_token'])

    def test_sparse_reads_do_not_limit_history_storage(self):
        for slug in ('kimi-k3.1-pro', 'qwen4-35b-a3b', 'glm-5.3', 'glm-5.4', 'mistral-large-4'):
            with self.subTest(slug=slug):
                config = load_config(slug)
                self.assertEqual(full_attention_share(config)['n_full'], 0)
                cache = kv_estimate({}, config)
                if slug == 'glm-5.4':
                    self.assertIsNone(cache['kv_bytes_per_token'])
                else:
                    self.assertGreater(cache['kv_bytes_per_token'], 0)

    def test_qwen_index_and_recurrent_state_are_separate(self):
        config = load_config('qwen4-35b-a3b')
        cache = kv_estimate({}, config)
        self.assertEqual(cache['kv_bytes_per_token'], 21120)
        self.assertGreater(cache['state_bytes'], 0)

    def test_kimi_sparse_index_is_counted_once_per_position(self):
        cache = kv_estimate({}, load_config('kimi-k3.1-pro'))
        self.assertEqual(cache['kv_bytes_per_token'], 30720)
        self.assertGreater(cache['state_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
