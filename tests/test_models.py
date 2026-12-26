"""Checks for the standalone NumPy forward passes."""

import unittest

import numpy as np

import albef
import bert
import clip
import gpt
import transformer


class ModelTests(unittest.TestCase):
    def assert_distribution(self, probabilities):
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-12)

    def test_forward_passes(self):
        self.assertEqual(transformer.output_probabilities.shape, (1, 37000))
        self.assertEqual(bert.masked_probabilities.shape, (2, 30522))
        self.assertEqual(bert.next_sentence_probabilities.shape, (2,))
        self.assertEqual(gpt.output_probabilities.shape, (8, 40478))
        self.assert_distribution(transformer.output_probabilities)
        self.assert_distribution(bert.masked_probabilities)
        self.assert_distribution(bert.next_sentence_probabilities)
        self.assert_distribution(gpt.output_probabilities)

    def test_gpt_cannot_read_future_tokens(self):
        probabilities = gpt.gpt(np.array([10, 20, 30, 40]))
        changed_probabilities = gpt.gpt(np.array([10, 20, 50, 60]))
        prefix_probabilities = gpt.gpt(np.array([10, 20]))
        np.testing.assert_allclose(probabilities[:2], prefix_probabilities, atol=1e-12)
        np.testing.assert_allclose(probabilities[:2], changed_probabilities[:2], atol=1e-12)
        self.assertFalse(np.allclose(probabilities[2:], changed_probabilities[2:], rtol=1e-8, atol=1e-12))

    def test_transformer_connects_encoder_and_decoder(self):
        source = np.array([10, 20, 30])
        outputs_shifted_right = np.array([transformer.hp["bos_id"], 40, 50, 60])
        probabilities = transformer.transformer(source, outputs_shifted_right=outputs_shifted_right)
        self.assertEqual(probabilities.shape, (4, 37000))
        self.assert_distribution(probabilities)

        changed_source = transformer.transformer(np.array([10, 25, 30]), outputs_shifted_right)
        self.assertFalse(np.array_equal(probabilities, changed_source))
        changed_target = transformer.transformer(source, np.array([transformer.hp["bos_id"], 40, 50, 65]))
        np.testing.assert_allclose(probabilities[:3], changed_target[:3], atol=1e-12)

        first_step = transformer.transformer(source)
        explicit_bos = transformer.transformer(source, np.array([transformer.hp["bos_id"]]))
        self.assertEqual(first_step.shape, (1, 37000))
        np.testing.assert_array_equal(first_step, explicit_bos)

    def test_bert_can_read_future_tokens(self):
        tokens = bert.inputs.copy()
        before, _ = bert.bert(tokens, bert.segment_ids, np.array([0]))
        tokens[-2] = 2000
        after, _ = bert.bert(tokens, bert.segment_ids, np.array([0]))
        self.assertFalse(np.allclose(before, after, rtol=1e-8, atol=1e-12))

    def test_bert_segment_embeddings(self):
        a, _ = bert.bert(bert.inputs, np.zeros(bert.hp["seq_len"], dtype=int), bert.masked_positions)
        b, _ = bert.bert(bert.inputs, np.ones(bert.hp["seq_len"], dtype=int), bert.masked_positions)
        self.assertFalse(np.allclose(a, b, rtol=1e-8, atol=1e-12))

    def test_albef_losses(self):
        for loss in (albef.loss_itc, albef.loss_itm, albef.loss_mlm):
            self.assertTrue(np.isfinite(loss) and loss > 0)
        # A one-hot target leaves the negative log likelihood; a soft one uses every score.
        logits = np.array([[2.0, 1.0, 0.0]])
        log_p = albef.log_softmax(logits, axis=1)[0]
        self.assertAlmostEqual(albef.cross_entropy(np.array([[1, 0, 0]]), logits), -log_p[0])
        self.assertAlmostEqual(albef.cross_entropy(np.array([[0.7, 0.2, 0.1]]), logits), -log_p @ [0.7, 0.2, 0.1])

    def test_albef_soft_targets(self):
        one_hot = np.eye(3, 5)
        targets = albef.soft_targets(one_hot, np.random.default_rng(0).normal(size=(3, 5)))
        np.testing.assert_allclose(targets.sum(axis=1), 1)
        self.assertTrue((targets > 0).all())
        np.testing.assert_array_equal(targets.argmax(axis=1), np.arange(3))

    def test_albef_queue(self):
        size, d = albef.hp["queue_size"], albef.hp["d_e"]
        self.assertEqual(albef.queue_i.shape, (size, d))
        saved = albef.queue_i, albef.queue_t
        new = np.ones((2, d))
        albef.update_queue(new, new)
        np.testing.assert_array_equal(albef.queue_i[:2], new)
        np.testing.assert_array_equal(albef.queue_i[2:], saved[0][:-2])
        albef.queue_i, albef.queue_t = saved

    def test_albef_momentum_model(self):
        # It has only ever seen the main weights, so it gives the main model's vectors.
        caption = albef.captions[0]
        main = albef.text_encoder(caption)
        np.testing.assert_allclose(albef.momentum_model(albef.text_encoder, caption), main)
        # Its own weights drive it, and the main weights are back in place afterwards.
        w, E = albef.w, albef.w_m["E"]
        albef.w_m["E"] = E[::-1]
        self.assertFalse(np.allclose(albef.momentum_model(albef.text_encoder, caption), main))
        albef.w_m["E"] = E
        self.assertIs(albef.w, w)
        self.assertNotIn("W_itm", albef.w_m)

    def test_albef_masking(self):
        captions = np.full((400, 50), 5000)
        captions[:, 0] = albef.hp["cls_id"]
        masked_captions, masked = albef.mask_tokens(captions)
        self.assertFalse(masked[:, 0].any())
        np.testing.assert_array_equal(masked_captions[~masked], captions[~masked])
        self.assertAlmostEqual(masked[:, 1:].mean(), 0.15, delta=0.02)
        self.assertAlmostEqual((masked_captions[masked] == albef.hp["mask_id"]).mean(), 0.8, delta=0.05)
        self.assertAlmostEqual((masked_captions[masked] == 5000).mean(), 0.1, delta=0.05)

    def test_albef_hard_negatives(self):
        similarities = np.array([[9.0, 5.0, 0.0], [0.0, 9.0, 5.0], [5.0, 0.0, 9.0]])
        picks = np.array([albef.sample_hard_negatives(similarities) for _ in range(500)])
        self.assertFalse((picks == np.arange(3)).any())
        self.assertTrue(((picks == [1, 2, 0]).mean(axis=0) > 0.95).all())

    def test_albef_patches(self):
        image = albef.images[0]
        patches = albef.patches(image)
        self.assertEqual(patches.shape, (256, 768))
        # Patches run left to right, then top to bottom.
        np.testing.assert_array_equal(patches[1], image[:, :16, 16:32].ravel())
        np.testing.assert_array_equal(patches[16], image[:, 16:32, :16].ravel())

    def test_albef_fusion_reads_the_image(self):
        z = albef.image_encoder(albef.images[0])
        self.assertEqual(z.shape, (257, 768))
        y = albef.text_encoder(albef.captions[0])
        fused = albef.fusion_encoder(y, z)
        self.assertEqual(fused.shape, y.shape)
        self.assertFalse(np.allclose(fused, albef.fusion_encoder(y, z[::-1] * 2), rtol=1e-8, atol=1e-12))
        # Cross-attention has no image positions of its own, so patch order alone changes nothing.
        np.testing.assert_allclose(fused, albef.fusion_encoder(y, z[::-1]), atol=1e-9)

    def test_heads_share_word_embeddings(self):
        x = gpt.token_embedding(gpt.inputs) + gpt.position_embedding(len(gpt.inputs))
        hidden = gpt.decoder(x)
        np.testing.assert_allclose(gpt.output_probabilities, gpt.softmax(hidden @ gpt.w["E"].T))
        x = (bert.token_embedding(bert.inputs) + bert.position_embedding(len(bert.inputs))
             + bert.segment_embedding(bert.segment_ids))
        x = bert.layer_norm(x, "embed")
        hidden = bert.encoder(x)
        x = bert.gelu(hidden[bert.masked_positions] @ bert.w["W_mlm"] + bert.w["b_mlm"])
        x = bert.layer_norm(x, "mlm")
        np.testing.assert_allclose(bert.masked_probabilities, bert.softmax(x @ bert.w["E"].T + bert.w["b_vocab"]))

    def test_layer_norm(self):
        for model, sublayer in ((bert, "self"), (gpt, "self"), (transformer, "self_enc")):
            x = np.ones((2, model.hp["d_model"]))
            x[0, 0] += 0.0001
            expected = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + model.hp["eps"])
            expected = model.w[f"gain_{sublayer}"][0] * expected + model.w[f"bias_{sublayer}"][0]
            np.testing.assert_allclose(model.layer_norm(x, sublayer, 0), expected)

    def test_dropout_defaults_to_identity(self):
        x = np.ones((8, 8))
        for model in (albef, bert, gpt, transformer):
            self.assertIs(model.dropout(x), x)

    def test_clip_embeddings_are_unit_length(self):
        for projection, features in ((clip.image_projection, clip.image_features),
                                     (clip.text_projection, clip.text_features)):
            np.testing.assert_allclose(np.linalg.norm(projection(features), axis=-1), 1)

    def test_clip_logits_are_scaled_cosine_similarities(self):
        self.assertEqual(clip.logits.shape, (clip.hp["N"], clip.hp["N"]))
        self.assertTrue((np.abs(clip.logits) <= clip.logit_scale() + 1e-9).all())
        # Without normalisation, rescaling the inputs would rescale the logits.
        np.testing.assert_allclose(clip.clip(10 * clip.image_features, clip.text_features), clip.logits)

    def test_clip_loss(self):
        self.assertTrue(np.isfinite(clip.loss))
        # With all-equal logits each pair is one of N equally likely choices.
        self.assertAlmostEqual(clip.clip_loss(np.zeros((4, 4))), np.log(4))
        self.assertLess(clip.clip_loss(100 * np.eye(4)), 1e-12)
        logits = clip.rng.normal(size=(4, 4))
        self.assertAlmostEqual(clip.clip_loss(logits), clip.clip_loss(logits.T))


if __name__ == "__main__":
    unittest.main()
