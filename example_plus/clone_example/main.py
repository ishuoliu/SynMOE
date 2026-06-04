import os
import torch
import logging
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler
from transformers import AdamW, get_linear_schedule_with_warmup

from preprocess import load_dataset_example
from models import SelfPEFTModel
from util import parse_args, set_seed, build_config_tokenizer_model

logger = logging.getLogger(__name__)

TRAIN_MODE_MAPPING = {
    "self_peft": SelfPEFTModel,
}


def train(args, train_dataset, eval_dataset, model, tokenizer):
    """ Train the model """
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler,
                                  batch_size=args.train_batch_size, num_workers=4, pin_memory=True)

    args.max_steps = args.num_train_epochs * len(train_dataloader)

    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.max_steps * 0.1,
                                                num_training_steps=args.max_steps)

    # Train!
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.train_batch_size // args.n_gpu)
    logger.info("  Total train batch size = %d", args.train_batch_size)
    logger.info("  Total optimization steps = %d", args.max_steps)

    losses, best_map = [], 0

    model.zero_grad()
    for idx in range(args.num_train_epochs):
        for step, batch in enumerate(tqdm(train_dataloader, total=len(train_dataloader))):
            inputs = batch[0].to(args.device)
            p_inputs = batch[1].to(args.device)
            n_inputs = batch[2].to(args.device)
            labels = batch[3].to(args.device)
            token_labels = batch[4].to(args.device)
            p_token_labels = batch[5].to(args.device)
            n_token_labels = batch[6].to(args.device)

            model.train()
            loss, vec = model(inputs, p_inputs, n_inputs, labels,
                              token_labels, p_token_labels, n_token_labels)



            if args.n_gpu > 1:
                loss = loss.mean()  # mean() to average on multi-gpu parallel training

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            losses.append(loss.item())

            if (step + 1) % 1000 == 0:
                logger.info("epoch {} step {} loss {}".format(idx, step + 1, round(np.mean(losses[-1000:]), 4)))

            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        results = evaluate(args, model, tokenizer, eval_dataset)
        for key, value in results.items():
            logger.info("  %s = %s", key, round(value, 4))

        if results['eval_map'] > best_map:
            best_map = results['eval_map']
            logger.info("  " + "*" * 20)
            logger.info("  Best map:%s", round(best_map, 4))
            logger.info("  " + "*" * 20)

            checkpoint_prefix = 'checkpoint-best-map'
            output_dir = os.path.join(args.output_dir, '{}'.format(checkpoint_prefix))
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            output_dir = os.path.join(output_dir, '{}'.format('model.bin'))
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), output_dir)
            logger.info("Saving model checkpoint to %s", output_dir)


def evaluate(args, model, tokenizer, eval_dataset):
    """ Evaluate the model """
    # eval_dataset = TextDataset(tokenizer, args, data_file)
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.eval_batch_size, num_workers=4)

    eval_output_dir = args.output_dir
    if not os.path.exists(eval_output_dir):
        os.makedirs(eval_output_dir)

    # Eval!
    logger.info("***** Running evaluation *****")
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    nb_eval_steps = 0
    model.eval()
    vecs = []
    labels = []
    for batch in eval_dataloader:
        inputs = batch[0].to(args.device)
        p_inputs = batch[1].to(args.device)
        n_inputs = batch[2].to(args.device)
        label = batch[3].to(args.device)
        token_labels = batch[4].to(args.device)
        p_token_labels = batch[5].to(args.device)
        n_token_labels = batch[6].to(args.device)

        with torch.no_grad():
            lm_loss, vec = model(inputs, p_inputs, n_inputs, label,
                                 token_labels, p_token_labels, n_token_labels)

            # lm_loss, vec = model(inputs, p_inputs, n_inputs, label)
            eval_loss += lm_loss.mean().item()
            vecs.append(vec.cpu().numpy())
            labels.append(label.cpu().numpy())
        nb_eval_steps += 1
    vecs = np.concatenate(vecs, 0)
    labels = np.concatenate(labels, 0)
    eval_loss = eval_loss / nb_eval_steps
    perplexity = torch.tensor(eval_loss)

    scores = np.matmul(vecs, vecs.T)
    dic = {}
    for i in range(scores.shape[0]):
        scores[i, i] = -1000000
        if int(labels[i]) not in dic:
            dic[int(labels[i])] = -1
        dic[int(labels[i])] += 1
    sort_ids = np.argsort(scores, axis=-1, kind='quicksort', order=None)[:, ::-1]
    MAP = []
    for i in range(scores.shape[0]):
        cont = 0
        label = int(labels[i])
        Avep = []
        for j in range(dic[label]):
            index = sort_ids[i, j]
            if int(labels[index]) == label:
                Avep.append((len(Avep) + 1) / (j + 1))
        MAP.append(sum(Avep) / dic[label])

    result = {
        "eval_loss": float(perplexity),
        "eval_map": float(np.mean(MAP))
    }

    return result


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices
    gpu_list = args.visible_devices.split(',')
    args.gpu_list = [int(x) for x in gpu_list]

    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device

    # set logging
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
    logger.info("device: %s, n_gpu: %s", device, args.n_gpu)

    # set seed
    set_seed(args.seed)

    # build model
    config, tokenizer, model = build_config_tokenizer_model(args)

    model = TRAIN_MODE_MAPPING[args.train_mode](model, config, tokenizer, args)
    logger.info("Training/evaluation parameters %s", args)

    # print(model)

    model.to(args.device)
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=args.gpu_list)

    # Training
    if args.do_train:
        train_dataset, _ = load_dataset_example(tokenizer, args, args.train_data_file)
        eval_dataset, _ = load_dataset_example(tokenizer, args, args.eval_data_file)
        # test_dataset, test_examples = load_dataset_example(tokenizer, args, args.test_data_file)

        # print(train_examples[0].input_tokens)
        # print(train_examples[0].origin_code)
        # assert False

        train(args, train_dataset, eval_dataset, model, tokenizer)

    # Evaluation
    results = {}

    if args.do_test:
        checkpoint_prefix = 'checkpoint-best-map/model.bin'
        output_dir = os.path.join(args.output_dir, '{}'.format(checkpoint_prefix))
        model_to_load = model.module if hasattr(model, 'module') else model
        model_to_load.load_state_dict(torch.load(output_dir))

        test_dataset, test_examples = load_dataset_example(tokenizer, args, args.test_data_file)
        result = evaluate(args, model, tokenizer, test_dataset)
        logger.info("***** Test results *****")
        for key in sorted(result.keys()):
            logger.info("  %s = %s", key, str(round(result[key] * 100 if "map" in key else result[key], 2)))


if __name__ == "__main__":
    main()