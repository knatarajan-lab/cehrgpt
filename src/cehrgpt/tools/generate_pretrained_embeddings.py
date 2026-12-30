import argparse

from cehrgpt.models.concept_name_encoder import embed_concept_names
from cehrgpt.models.tokenization_hf_cehrgpt import CehrGptTokenizer


def main(args):
    tokenizer = CehrGptTokenizer.from_pretrained(args.tokenizer_path)
    embed_concept_names(
        tokenizer.concept_name_mapping,
        args.encoder,
        args.output_folder_path,
        args.batch_size,
    )


def create_arg_parser():
    parser = argparse.ArgumentParser(description="Create pretrained embeddings")
    parser.add_argument(
        "--tokenizer_path",
        dest="tokenizer_path",
        action="store",
        help="The path for the vocabulary json file",
        required=True,
    )
    parser.add_argument(
        "--encoder",
        dest="encoder",
        action="store",
        default="dunzhang/stella_en_1.5B_v5",
        help="The encoder of the Hugging Face hub that embeds the concept names",
    )
    parser.add_argument(
        "--batch_size",
        dest="batch_size",
        type=int,
        default=16,
        action="store",
        help="Batch size to process the concept_names",
        required=True,
    )
    parser.add_argument(
        "--output_folder_path",
        dest="output_folder_path",
        action="store",
        help="Output folder path for saving the embeddings and concept_names",
        required=True,
    )
    return parser


if __name__ == "__main__":
    main(create_arg_parser().parse_args())
