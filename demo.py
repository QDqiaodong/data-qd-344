from decode_batch import BigramModel, CapacityExceeded, Decoder


def main():
    model = BigramModel(('seed', 'reply', 'repeat', 'end'),
                        ((0, 3, 0, 0), (0, 0, 0, 3), (0, 0, 3, 0), (0, 0, 0, 3)), 'end')
    decoder = Decoder(model, capacity=2, batch_size=2)
    decoder.submit('short', ['seed'], 4)
    decoder.submit('long', ['repeat'], 3)
    try:
        decoder.submit('overflow', ['seed'], 1)
    except CapacityExceeded as exc:
        print(f'admission rejected: {exc}')
    while batch := decoder.step():
        print([(row.request_id, row.token, row.finish) for row in batch])


if __name__ == '__main__':
    main()
