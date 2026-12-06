import { readFile } from 'node:fs/promises';import { validateModel,predict,extractFeatures } from './inference.mjs';
const model=validateModel(JSON.parse(await readFile(process.argv[2],'utf8'))),fixture=JSON.parse(await readFile(process.argv[3],'utf8'));
const results=fixture.raw_features.map(f=>predict(model,f).probabilities);
if(process.argv[4]){const trial=JSON.parse(await readFile(process.argv[4],'utf8'));process.stdout.write(JSON.stringify({probabilities:results,features:extractFeatures(trial.frames,trial.calibration,model.representation)}));}else process.stdout.write(JSON.stringify(results));
