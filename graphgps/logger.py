import logging
import time

import numpy as np
import torch
from scipy.stats import stats
from sklearn.metrics import accuracy_score, precision_score, recall_score, \
    f1_score, roc_auc_score, mean_absolute_error, mean_squared_error, \
    confusion_matrix
from sklearn.metrics import r2_score
from torch_geometric.graphgym import get_current_gpu_usage
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.logger import infer_task, Logger
from torch_geometric.graphgym.utils.io import dict_to_json, dict_to_tb
from torchmetrics.functional import auroc

import graphgps.metrics_ogb as metrics_ogb
from graphgps.metric_wrapper import MetricWrapper


def accuracy_SBM(targets, pred_int):
    """Accuracy eval for Benchmarking GNN's PATTERN and CLUSTER datasets.
    https://github.com/graphdeeplearning/benchmarking-gnns/blob/master/train/metrics.py#L34
    """
    S = targets
    C = pred_int
    CM = confusion_matrix(S, C).astype(np.float32)
    nb_classes = CM.shape[0]
    targets = targets.cpu().detach().numpy()
    nb_non_empty_classes = 0
    pr_classes = np.zeros(nb_classes)
    for r in range(nb_classes):
        cluster = np.where(targets == r)[0]
        if cluster.shape[0] != 0:
            pr_classes[r] = CM[r, r] / float(cluster.shape[0])
            if CM[r, r] > 0:
                nb_non_empty_classes += 1
        else:
            pr_classes[r] = 0.0
    acc = np.sum(pr_classes) / float(nb_classes)
    return acc

def statistical_parity(pred, sens):
    """
    SP = | P(ŷ=1 | sens=0) - P(ŷ=1 | sens=1) |
    """
    group0 = pred[sens == 0]
    group1 = pred[sens == 1]
    if len(group0) == 0 or len(group1) == 0:
        return 0.0
    return abs(group0.float().mean().item() - group1.float().mean().item())



def equal_opportunity(true, pred, sens):
    """
    EO = | TPR(sens=0) - TPR(sens=1) |
    TPR = P(ŷ=1 | y=1, sens=g)
    """
    mask_pos = (true == 1)
    true_pos_0 = pred[(sens == 0) & mask_pos]
    true_pos_1 = pred[(sens == 1) & mask_pos]
    if len(true_pos_0) == 0 or len(true_pos_1) == 0:
        return 0.0
    return abs(true_pos_0.float().mean().item() - true_pos_1.float().mean().item())

printcnt = 0

def fair_metric(val_labels,val_preds,sens_test,sens2_test):
    global printcnt
    printcnt += 1;
    PrintcntSH = 1000

    val_y=val_labels.cpu().numpy()

    # list 4 sub-sensitive group sa&sb
    idxs_subsens = [];
    for sa in range(0,2):
        for sb in range(0,2):
            idxs_subsens.append((sens_test == sa) & (sens2_test == sb))

    # sa&sb & y = 1
    idxs_subsens_y1 = [(idx_ssub & (val_y == 1)).to(torch.bool) for idx_ssub in idxs_subsens]

    # y^ = 1
    pred_y = (val_preds.squeeze() > 0).type_as(val_labels).cpu().numpy()

    # pre calculate
    sumss = [sum(idx_ssub) for idx_ssub in idxs_subsens]
    sumss_py1 = [sum(pred_y[idx_ssub]) for idx_ssub in idxs_subsens]
    sumss_y1 = [sum(idx_sysub) for idx_sysub in idxs_subsens_y1]
    sumss_y1_py1 = [sum(pred_y[idx_sysub]) for idx_sysub in idxs_subsens_y1]

    # calculate SP
    SP_subs = [(1 if sumss[x] == 0 else sumss_py1[x]/sumss[x]) for x in range(0,4)]
    SPd = max(SP_subs) - min(SP_subs)
    SPv = np.var(SP_subs)
    if (printcnt % PrintcntSH == 0):
        print("\tSP", SP_subs)
        for x in range(0,4):
            print("\tSP sub-sens:",sumss_py1[x],":",sumss[x])

    # calculate EO
    EO_subs = [(1 if sumss_y1[x] == 0 else sumss_y1_py1[x]/sumss_y1[x]) for x in range(0,4)]
    EOd = max(EO_subs) - min(EO_subs)
    EOv = np.var(EO_subs)
    if (printcnt % PrintcntSH == 0):
        print("\tEO", EO_subs)
        for x in range(0,4):
            print("\tEO sub-sens:",sumss_y1_py1[x],":",sumss_y1[x])

    # calculate UC
    UC_subs = [(1 if sumss_py1[x] == 0 else sumss_y1_py1[x]/sumss_py1[x]) for x in range(0,4)]
    UCd = max(UC_subs) - min(UC_subs)
    UCv = np.var(UC_subs)
    if (printcnt % PrintcntSH == 0):
        print("\tUC", UC_subs)
        for x in range(0,4):
            print("\tUC sub-sens:",sumss_y1_py1[x],":",sumss_py1[x])

    # old : sp = abs(sum(pred_y[idx1_s0])/sum(idx1_s0)-sum(pred_y[idx1_s1])/sum(idx1_s1))
    # old : eo = abs(sum(pred_y[idx1_s0_y1])/sum(idx1s0_y1)-sum(pred_y[idx1_s1_y1])/sum(idx_s1_y1))

    # return SP_subs, EO_subs, UC_subs
    return SPd, SPv, EOd, EOv, UCd, UCv

class CustomLogger(Logger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Whether to run comparison tests of alternative score implementations.
        self.test_scores = False
        self._sens1 = []   # 新增存放 sensitive 属性
        self._sens2 = []

    def reset(self):
        super().reset()
        self._sens1 = []
        self._sens2 = []
        
    # basic properties
    def basic(self):
        stats = {
            'loss': round(self._loss / self._size_current, max(8, cfg.round)),
            'lr': round(self._lr, max(8, cfg.round)),
            'params': self._params,
            'time_iter': round(self.time_iter(), cfg.round),
        }
        gpu_memory = get_current_gpu_usage()
        if gpu_memory > 0:
            stats['gpu_memory'] = gpu_memory
        return stats
    


    # task properties
    def classification_binary(self):
        #print('self.true before in classfication_bianry',len(self._true))
        true = torch.cat(self._true).squeeze(-1)
        #print('self.true after in classfication_bianry',true)
        pred_score = torch.cat(self._pred)
        pred_int = self._get_pred_int(pred_score)

        # === 计算 fairness ===
        if hasattr(self, "_sens1") and hasattr(self, "_sens2"):
            #print('success!!')
            #print('self._sens1 in classfication_bianry',len(self._sens1))
            sens1 = torch.cat(self._sens1).squeeze(-1)
            sens2 = torch.cat(self._sens2).squeeze(-1)
            #print('self._sens1 in classfication_bianry',sens1)
            #sp = statistical_parity(pred_int, sens1,sens2)
            #eo = equal_opportunity(true, pred_int, sens1,sens2)
            sp, SPv, eo, EOv, UCd, UCv=fair_metric(true,pred_int,sens1,sens2)
        else:
            print('fail!!')
            sp, eo = 0.0, 0.0
       
        if true.shape[0] < 1e7:  # AUROC computation for very large datasets is too slow.
            # TorchMetrics AUROC on GPU if available.
            auroc_score = auroc(
                pred_score.to(torch.device(cfg.device)),
                true.to(torch.device(cfg.device)),
                task="binary"
            )
            if self.test_scores:
                # SK-learn version.
                try:
                    r_a_score = roc_auc_score(true.cpu().numpy(),
                                              pred_score.cpu().numpy())
                except ValueError:
                    r_a_score = 0.0
                assert np.isclose(float(auroc_score), r_a_score)
        else:
            auroc_score = 0.

        reformat = lambda x: round(float(x), cfg.round)
        res = {
            'accuracy': reformat(accuracy_score(true, pred_int)),
            'precision': reformat(precision_score(true, pred_int)),
            'recall': reformat(recall_score(true, pred_int)),
            'f1': reformat(f1_score(true, pred_int)),
            'auc': reformat(auroc_score),
            'SPd': reformat(sp),
            'EOd': reformat(eo),
            'SPv': reformat(SPv),
            'EOv': reformat(EOv),
        }
        if cfg.metric_best == 'accuracy-SBM':
            res['accuracy-SBM'] = reformat(accuracy_SBM(true, pred_int))
        return res

    def classification_multi(self):
        true, pred_score = torch.cat(self._true), torch.cat(self._pred)
        pred_int = self._get_pred_int(pred_score)
        reformat = lambda x: round(float(x), cfg.round)

        res = {
            'accuracy': reformat(accuracy_score(true, pred_int)),
            'f1': reformat(f1_score(true, pred_int,
                                    average='macro', zero_division=0)),
        }
        if cfg.metric_best == 'accuracy-SBM':
            res['accuracy-SBM'] = reformat(accuracy_SBM(true, pred_int))
        if true.shape[0] < 1e7:
            # AUROC computation for very large datasets runs out of memory.
            # TorchMetrics AUROC on GPU is much faster than sklearn for large ds
            res['auc'] = reformat(auroc(pred_score.to(torch.device(cfg.device)),
                                        true.to(torch.device(cfg.device)).squeeze(),
                                        num_classes=pred_score.shape[1],
                                        average='macro'))

            if self.test_scores:
                # SK-learn version.
                sk_auc = reformat(roc_auc_score(true, pred_score.exp(),
                                                average='macro',
                                                multi_class='ovr'))
                assert np.isclose(sk_auc, res['auc'])

        return res

    def classification_multilabel(self):
        true, pred_score = torch.cat(self._true), torch.cat(self._pred)
        reformat = lambda x: round(float(x), cfg.round)

        # Send to GPU to speed up TorchMetrics if possible.
        true = true.to(torch.device(cfg.device))
        pred_score = pred_score.to(torch.device(cfg.device))
        acc = MetricWrapper(metric='accuracy',
                            target_nan_mask='ignore-mean-label',
                            threshold=0.,
                            cast_to_int=True)
        ap = MetricWrapper(metric='averageprecision',
                           target_nan_mask='ignore-mean-label',
                           pos_label=1,
                           cast_to_int=True)
        auroc = MetricWrapper(metric='auroc',
                              target_nan_mask='ignore-mean-label',
                              pos_label=1,
                              cast_to_int=True)
        results = {
            'accuracy': reformat(acc(pred_score, true)),
            'ap': reformat(ap(pred_score, true)),
            'auc': reformat(auroc(pred_score, true)),
        }

        if self.test_scores:
            # Compute metric by OGB Evaluator methods.
            true = true.cpu().numpy()
            pred_score = pred_score.cpu().numpy()
            ogb = {
                'accuracy': reformat(metrics_ogb.eval_acc(
                    true, (pred_score > 0.).astype(int))['acc']),
                'ap': reformat(metrics_ogb.eval_ap(true, pred_score)['ap']),
                'auc': reformat(
                    metrics_ogb.eval_rocauc(true, pred_score)['rocauc']),
            }
            assert np.isclose(ogb['accuracy'], results['accuracy'])
            assert np.isclose(ogb['ap'], results['ap'])
            assert np.isclose(ogb['auc'], results['auc'])

        return results

    def subtoken_prediction(self):
        from ogb.graphproppred import Evaluator
        evaluator = Evaluator('ogbg-code2')

        seq_ref_list = []
        seq_pred_list = []
        for seq_pred, seq_ref in zip(self._pred, self._true):
            seq_ref_list.extend(seq_ref)
            seq_pred_list.extend(seq_pred)

        input_dict = {"seq_ref": seq_ref_list, "seq_pred": seq_pred_list}
        result = evaluator.eval(input_dict)
        result['f1'] = result['F1']
        del result['F1']
        return result

    def regression(self):
        true, pred = torch.cat(self._true), torch.cat(self._pred)
        reformat = lambda x: round(float(x), cfg.round)
        return {
            'mae': reformat(mean_absolute_error(true, pred)),
            'r2': reformat(r2_score(true, pred, multioutput='uniform_average')),
            'spearmanr': reformat(eval_spearmanr(true.numpy(),
                                                 pred.numpy())['spearmanr']),
            'mse': reformat(mean_squared_error(true, pred)),
            'rmse': reformat(mean_squared_error(true, pred, squared=False)),
        }

    def update_stats(self, true, sens1, sens2, pred, loss, lr, time_used, params,
                     dataset_name=None, **kwargs):
        if dataset_name == 'ogbg-code2':
            assert true['y_arr'].shape[1] == len(pred)  # max_seq_len (5)
            assert true['y_arr'].shape[0] == pred[0].shape[0]  # batch size
            batch_size = true['y_arr'].shape[0]

            # Decode the predicted sequence tokens, so we don't need to store
            # the logits that take significant memory.
            from graphgps.loader.ogbg_code2_utils import idx2vocab, \
                decode_arr_to_seq
            arr_to_seq = lambda arr: decode_arr_to_seq(arr, idx2vocab)
            mat = []
            for i in range(len(pred)):
                mat.append(torch.argmax(pred[i].detach(), dim=1).view(-1, 1))
            mat = torch.cat(mat, dim=1)
            seq_pred = [arr_to_seq(arr) for arr in mat]
            seq_ref = [true['y'][i] for i in range(len(true['y']))]
            pred = seq_pred
            true = seq_ref
        else:
            assert true.shape[0] == pred.shape[0]
            batch_size = true.shape[0]
        self._iter += 1
        self._true.append(true)
        self._pred.append(pred)
        self._size_current += batch_size
        self._loss += loss * batch_size
        self._lr = lr
        self._params = params
        self._time_used += time_used
        self._time_total += time_used

        if sens1 is not None and sens2 is not None:
            # 保证 batch 级别一一对应
            #print("Logger check update")
            #print(len(self._sens1),len(self._true))
            
            self._sens1.append(sens1)
            self._sens2.append(sens2)
            assert len(self._sens2) == len(self._true)
            #print(len(self._sens1),len(self._true))

        for key, val in kwargs.items():
            if key not in self._custom_stats:
                self._custom_stats[key] = val * batch_size
            else:
                self._custom_stats[key] += val * batch_size

    def write_epoch(self, cur_epoch):
        start_time = time.perf_counter()
        basic_stats = self.basic()

        if self.task_type == 'regression':
            task_stats = self.regression()
        elif self.task_type == 'classification_binary':
            task_stats = self.classification_binary()
        elif self.task_type == 'classification_multi':
            task_stats = self.classification_multi()
        elif self.task_type == 'classification_multilabel':
            task_stats = self.classification_multilabel()
        elif self.task_type == 'subtoken_prediction':
            task_stats = self.subtoken_prediction()
        else:
            raise ValueError('Task has to be regression or classification')

        epoch_stats = {'epoch': cur_epoch,
                       'time_epoch': round(self._time_used, cfg.round)}
        eta_stats = {'eta': round(self.eta(cur_epoch), cfg.round),
                     'eta_hours': round(self.eta(cur_epoch) / 3600, cfg.round)}
        custom_stats = self.custom()

        if self.name == 'train':
            stats = {
                **epoch_stats,
                **eta_stats,
                **basic_stats,
                **task_stats,
                **custom_stats
            }
        else:
            stats = {
                **epoch_stats,
                **basic_stats,
                **task_stats,
                **custom_stats
            }

        # print
        logging.info('{}: {}'.format(self.name, stats))
        # json
        dict_to_json(stats, '{}/stats.json'.format(self.out_dir))
        # tensorboard
        if cfg.tensorboard_each_run:
            dict_to_tb(stats, self.tb_writer, cur_epoch)
        self.reset()
        if cur_epoch < 3:
            logging.info(f"...computing epoch stats took: "
                         f"{time.perf_counter() - start_time:.2f}s")
        return stats


def create_logger():
    """
    Create logger for the experiment

    Returns: List of logger objects

    """
    loggers = []
    names = ['train', 'val', 'test']
    for i, dataset in enumerate(range(cfg.share.num_splits)):
        loggers.append(CustomLogger(name=names[i], task_type=infer_task()))
    return loggers


def eval_spearmanr(y_true, y_pred):
    """Compute Spearman Rho averaged across tasks.
    """
    res_list = []

    if y_true.ndim == 1:
        res_list.append(stats.spearmanr(y_true, y_pred)[0])
    else:
        for i in range(y_true.shape[1]):
            # ignore nan values
            is_labeled = ~np.isnan(y_true[:, i])
            res_list.append(stats.spearmanr(y_true[is_labeled, i],
                                            y_pred[is_labeled, i])[0])

    return {'spearmanr': sum(res_list) / len(res_list)}
