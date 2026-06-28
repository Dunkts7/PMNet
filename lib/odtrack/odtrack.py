import math
import os
from typing import List
import numpy as np

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones

from lib.models.layers.head import build_box_head
from lib.models.odtrack.vit import vit_base_patch16_224, vit_large_patch16_224
from lib.models.odtrack.vit_ce import vit_large_patch16_224_ce, vit_base_patch16_224_ce
from lib.utils.box_ops import box_xyxy_to_cxcywh
from PIL import Image
from torchvision import transforms




class ODTrack(nn.Module):
    """ This is the base class for MMTrack """

    def __init__(self, transformer, box_head, aux_loss=False, head_type="CORNER", token_len=1):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

        # track query: save the history information of the previous frame
        self.track_query_rgb = None
        self.track_query_tir = None
        self.token_len_rgb = token_len
        self.token_len_tir = token_len


    def renorm_img(self,img):
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        reverse_mean = [-i/j for i,j in zip(mean,std)]
        reverse_std = [1/j for j in std]
        img_new = transforms.Normalize(reverse_mean, reverse_std)(img)
        return img_new
    
    def forward(self, 
                template: torch.Tensor,
                search: torch.Tensor,
                ce_template_mask_rgb=None,
                ce_template_mask_tir=None,
                ce_keep_rate=None,
                return_last_attn=False,
                ):
        out_dict = []

        for e in range(int(len(search)/2)):
            x_rgb, aux_dict_rgb = self.backbone(z=template[:int(len(template)/2)].copy(), x=search[e],
                                    ce_template_mask=ce_template_mask_rgb, ce_keep_rate=ce_keep_rate,
                                    return_last_attn=return_last_attn, track_query=self.track_query_rgb, token_len=self.token_len_rgb)

            x_tir, aux_dict_tir = self.backbone(z=template[int(-len(template)/2):].copy(), x=search[e+int(len(search)/2)],
                                    ce_template_mask=ce_template_mask_tir, ce_keep_rate=ce_keep_rate,
                                    return_last_attn=return_last_attn, track_query=self.track_query_tir, token_len=self.token_len_tir)

            x = torch.cat([x_rgb, x_tir], 2 )
            
            aux_dict = {'aux_dict_rgb':aux_dict_rgb, 'aux_dict_tir':aux_dict_tir}

            # x= (x_rgb + x_tir ) / 2

            feat_last = x
            
            if isinstance(x, list):
                feat_last = x[-1]

            enc_opt = feat_last[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
            
            # if self.backbone.add_cls_token:
            self.track_query_rgb = (x_rgb[:, :self.token_len_rgb].clone()).detach() # stop grad  (B, N, C)
            self.track_query_tir = (x_tir[:, :self.token_len_tir].clone()).detach() # stop grad  (B, N, C)



            att = torch.matmul(enc_opt, x[:, :1].transpose(1, 2))  # (B, HW, N)
            opt = (enc_opt.unsqueeze(-1) * att.unsqueeze(-2)).permute((0, 3, 2, 1)).contiguous()  # (B, HW, C, N) --> (B, N, C, HW)

            # Forward head
            out = self.forward_head(opt, None)

            out.update(aux_dict)
            out['backbone_feat'] = x

            out_dict.append(out)

        return out_dict

    def forward_head(self, opt, gt_score_map=None):
        """
        enc_opt: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        # opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)

            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)

            out = {'pred_boxes': outputs_coord_new,
                    'score_map': score_map_ctr,
                    'size_map': size_map,
                    'offset_map': offset_map}

            return out
        else:
            raise NotImplementedError


def build_odtrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))  # This is your Project Root
    pretrained_path = os.path.join(current_dir, '../../../pretrained_networks')
    if cfg.MODEL.PRETRAIN_FILE and ('ODTrack' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = cfg.MODEL.PRETRAIN_FILE

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                        add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
                                        attn_type=cfg.MODEL.BACKBONE.ATTN_TYPE,)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch16_224':
        backbone = vit_large_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                         add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
                                         attn_type=cfg.MODEL.BACKBONE.ATTN_TYPE,
                                         )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce':
        backbone = vit_base_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
                                           )
        # # for RGBT hidden_dim
        hidden_dim = backbone.embed_dim + backbone.embed_dim
        # hidden_dim = backbone.embed_dim

        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch16_224_ce':
        backbone = vit_large_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                            add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
                                            )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    else:
        raise NotImplementedError


    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    model = ODTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
        token_len=cfg.MODEL.BACKBONE.TOKEN_LEN,
    )

    if training:
        pretrained_file = '/data/guoyuanzhi/ODTrack_ep0300.pth.tar'
        checkpoint = torch.load(pretrained_file, map_location="cpu")
        
        for k,v in checkpoint["net"].items():
                if k in ['box_head.conv1_ctr.0.weight','box_head.conv1_offset.0.weight','box_head.conv1_size.0.weight']:
                    v = torch.cat([v,v],1)
                    checkpoint["net"][k]=v
        
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print("missing keys:", missing_keys)
        print("unexpected keys:", unexpected_keys)
        print('Load pretrained model from: ' + pretrained)






        # if training and ('OSTrack' in cfg.MODEL.PRETRAIN_FILE or 'DropTrack' in cfg.MODEL.PRETRAIN_FILE):
        #     checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu")
        # param_dict_rgbt = dict()
        # if 'DropTrack' in cfg.MODEL.PRETRAIN_FILE:
        #     for k,v in checkpoint["net"].items():
        #         if k in ['box_head.conv1_ctr.0.weight','box_head.conv1_offset.0.weight','box_head.conv1_size.0.weight']:
        #             v = torch.cat([v,v],1)
        #              # v = v
        #         # elif 'pos_embed_x' in k:
        #         #     v = resize_pos_embed(v, 24, 24) + checkpoint["net"]['backbone.temporal_pos_embed_x']
        #         # elif 'pos_embed_z' in k:
        #         #     v = resize_pos_embed(v, 12, 12) + checkpoint["net"]['backbone.temporal_pos_embed_z']
        #         else:
        #             v = v
        #     param_dict_rgbt[k] = v

    return model
