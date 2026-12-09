import fs from 'node:fs';
import path from 'node:path';
import {
  COMP_VOCAB_SPEC,
  KINGDOM_VOCAB_SPEC,
  VOCAB_SPEC,
  buildVocabMaps,
} from './vocab';

const outDir = path.resolve('ink-sanguosha-ai/checkpoints');
fs.mkdirSync(outDir, { recursive: true });

fs.writeFileSync(path.join(outDir, 'vocab.json'), JSON.stringify(VOCAB_SPEC, null, 2));
fs.writeFileSync(path.join(outDir, 'vocab_maps.json'), JSON.stringify(buildVocabMaps('standard')));

fs.writeFileSync(path.join(outDir, 'vocab_kingdoms.json'), JSON.stringify(KINGDOM_VOCAB_SPEC, null, 2));
fs.writeFileSync(path.join(outDir, 'vocab_maps_kingdoms.json'), JSON.stringify(buildVocabMaps('kingdoms')));

fs.writeFileSync(path.join(outDir, 'vocab_competitive.json'), JSON.stringify(COMP_VOCAB_SPEC, null, 2));
fs.writeFileSync(path.join(outDir, 'vocab_maps_competitive.json'), JSON.stringify(buildVocabMaps('competitive')));

console.log('Exported vocab & vocab_maps JSONs (standard, kingdoms, competitive) to', outDir);
