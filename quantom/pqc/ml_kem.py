import oqs

# サーバー側：鍵ペアを生成
with oqs.KeyEncapsulation("ML-KEM-768") as server:
    public_key = server.generate_keypair()

    # クライアント側：共有秘密を生成
    with oqs.KeyEncapsulation("ML-KEM-768") as client:
        ciphertext, client_secret = client.encap_secret(public_key)

    # サーバー側：共有秘密を復元
    server_secret= server.decap_secret(ciphertext)

    # 結果を確認
    print("Shared secret match:", client_secret == server_secret)
    print("Public key size:", len(public_key))
    print("Ciphertext size:", len(ciphertext))
    print("Shared secret size:", len(client_secret))